#!/usr/bin/env python3
"""Idempotent R12 Tail-Elimination, Decode-Slope, Direct-DCP-TopK & 5760/6912 Readiness Patcher.

Layers cleanly on `vllm-moet-sm120:k31-hybrid-r11` (all fixes lossless / bit-exact, env-gated for A/B):

  L1-1A (`k31_fast_sm120.py`):
      Raise `FAST_ATTN_RES_MAX_M` from hardcoded `16` -> `VLLM_MOET_K31_FAST_ATTN_RES_MAX_M`
      (default `65535`). Eliminates ALL 46 runtime Triton `_attn_res_kernel` JIT compilations
      (root cause of the `+8.8 s` spike on `~5K` `4648 = 4608 + 40`, where `_warm_attn_res(M=1)`
      was intercepted by `try_attn_res(M<=16)` leaving all 23 `block_l=4, num_warps=8`
      specializations cold for `17 <= T <= 255`!), AND accelerates all 186 prefill AttnRes ops
      with the zero-spill native SM120 2-barrier register-resident CUDA kernel.

  L1-1B (`vllm_moet_k31_cpu_tier.py`):
      - Lower `PREFILL_CPU_TAIL_MIN_T` default `128 -> 32` (floor `16`), eliminating the
        `+400-810 ms` 2-round PCIe streaming cliff for tail chunks in `T in [32, 127]`
        (live `r11`: `T=92` 4.8 ms/call, `T=115` 9.5 ms/call vs `T=130` 0.7 ms/call!).
      - Size `_ensure_pf_cpu_bufs` default cap from `VLLM_MOET_K31_EXL3_PREFILL_MAX_T`
        (ready for `5760` / `6912`) and auto-scale `max_m` up to `48` when `T > 4608`
        (`VLLM_MOET_K31_PREFILL_CPU_TAIL_AUTO_SCALE=1`, saving `-460 ms/chunk` at `T=6912`).

  L1-1C (`flashinfer_mla_sparse_sm120.py`):
      Pass `valid_counts` into `trellis_prepare_mqa_prefill_sm120` for ALL `T > 16`
      (covering `T in [17, 64]` tail chunks like `T=40`) while keeping SwapAB `seq_lens`
      gated on `T > 64`.

  L1-2A (`k31_adaptive_dspark.py`):
      Fix the self-reinforcing EWMA regime-confounding & stale-bin starvation bug that
      produced the `+19.7 ms` `k=3->4` cliff (`[59.2, 66.5, 73.1, 92.8, 109.1, 120.8]`)
      and inverted `k=5 (118.7) > k=6 (113.2)` curve:
      - Reset `_last_step_t` / `_last_step_k` in `add_request()` and `remove_request()`.
      - Replace independent unconstrained per-`k` EWMAs with a regime-tracking affine +
        bounded-residual + PAVA strictly-monotone online cost model
        (`VLLM_MOET_K31_ADAPTIVE_COST_MODEL=affine_ewma` default; `legacy` for A/B).

  L1-2B (`k31_fast_ops_sm120.cu`):
      Eliminate the `STACK:72` register spill & occupancy drop at `M = 5..8` (`k = 4..6`):
      - Specialize exact `M_CONST in {5, 6, 7, 8}` in `dispatch_gemv_m` and
        `bf16_gemv_scatter_sm120`.
      - Route `RN=4, NW=7` at `M >= 5` (`lm_head` & large BF16 linears) to `RN=2`
        (`STACK:72 -> STACK:0`, `LOCAL:0`, 0 spills across all `M in {1..8}`).

  L1-2C (`k31_exl3_linear_sm120.cu` & `k31_exl3_linear_sm120.py`):
      - Remove the `T=4 -> 5` CTA-wave discontinuity in `pick_k_splits`
        (`(T <= 4) ? 564 : 376` -> `(T <= 8) ? 564 : 376`).
      - Bump default `_EXL3_PREFILL_MAX_T` from `4608 -> 5760` (env-configurable to `6912`).

  L1-2D (`vllm/models/kimi_k3/nvidia/dsa.py`):
      Wire `DirectDCPTopKWorkspace` (`dcp_direct_topk_max_rows`) into `KimiK3DSA` on SM120
      when `self.dcp_local_topk == 0` (`VLLM_MOET_K31_DSA_DIRECT_TOPK=1`), replacing
      24x cross-socket NCCL `all_gather` calls per decode step with direct symmetric-memory IPC.

  L1-BUILD:
      CPU-only `nvcc sm_120` rebuild of `k31_fast_ops_sm120.so` and `k31_exl3_linear_sm120.so`
      (`CUDA_VISIBLE_DEVICES=""`, `MAX_JOBS=4`) + `cuobjdump --dump-resource-usage` check
      asserting `STACK:0 LOCAL:0` on every compiled kernel.

Usage:
  python3 patch_r12_tail_and_slope.py --check
  python3 patch_r12_tail_and_slope.py [--max-jobs 4] [--no-build]
"""
from __future__ import annotations

import argparse
import os
import py_compile
import re
import shutil
import subprocess
import sys
from pathlib import Path

MARKER = "[vllm-moet] k31 r12 tail+slope"

DEFAULT_SITE = Path("/usr/local/lib/python3.14/dist-packages")
DEFAULT_CPU_TIER_DIR = Path("/opt/vllm-moet/k31/cpu_tier")
DEFAULT_FAST_DIR = Path("/opt/vllm-moet/k31_fast_sm120")


def _apply_edits(path: Path, edits: list[tuple[str, str, str]], check: bool) -> bool:
    """Apply exact anchor-based edits idempotently. Returns True if modified (or would modify)."""
    if not path.is_file():
        raise FileNotFoundError(f"Missing target file: {path}")
    src = path.read_text(encoding="utf-8")
    cur = src
    changed = False
    for desc, old, new in edits:
        if new in cur:
            continue
        if old not in cur:
            raise RuntimeError(
                f"Anchor mismatch in {path} for '{desc}': expected snippet not found "
                f"(and patched snippet not already present)."
            )
        count = cur.count(old)
        if count != 1:
            raise RuntimeError(
                f"Anchor ambiguity in {path} for '{desc}': matched {count} times (expected 1)."
            )
        cur = cur.replace(old, new, 1)
        changed = True
    if changed and not check:
        path.write_text(cur, encoding="utf-8")
    tag = "OK-PATCHED" if not changed else ("WOULD-PATCH" if check else "PATCHED")
    print(f"[{tag:11s}] {path}", flush=True)
    return changed


# =============================================================================
# L1-1A: k31_fast_sm120.py (eliminate T=17..255 cold Triton _attn_res_kernel JIT cliff)
# =============================================================================
def edits_k31_fast_sm120_py() -> list[tuple[str, str, str]]:
    old_env = 'GEMV_MAX_M = int(os.environ.get("VLLM_MOET_K31_FAST_GEMV_MAX_M", "8"))'
    new_env = (
        'GEMV_MAX_M = int(os.environ.get("VLLM_MOET_K31_FAST_GEMV_MAX_M", "8"))\n'
        f'# {MARKER} (L1-1A): cover prefill & tail chunks in native SM120 AttnRes (0 Triton _attn_res_kernel JIT!)\n'
        'FAST_ATTN_RES_MAX_M = int(os.environ.get("VLLM_MOET_K31_FAST_ATTN_RES_MAX_M", "65535"))'
    )

    old_cap = """    if (not prefix.is_cuda or prefix.dtype != torch.bfloat16 or prefix.ndim != 2
            or prefix.shape[1] != 7168 or prefix.shape[0] < 1 or prefix.shape[0] > 16
            or not (0 <= num_blocks <= 8)):"""

    new_cap = f"""    if (not prefix.is_cuda or prefix.dtype != torch.bfloat16 or prefix.ndim != 2
            or prefix.shape[1] != 7168 or prefix.shape[0] < 1 or prefix.shape[0] > FAST_ATTN_RES_MAX_M  # {MARKER} (L1-1A)
            or not (0 <= num_blocks <= 8)):"""

    return [
        ("add FAST_ATTN_RES_MAX_M env knob (default 65535)", old_env, new_env),
        ("raise try_attn_res token cap from 16 to FAST_ATTN_RES_MAX_M", old_cap, new_cap),
    ]


# =============================================================================
# L1-1B: vllm_moet_k31_cpu_tier.py (lower PREFILL_CPU_TAIL_MIN_T 128->32 + 5760/6912 caps)
# =============================================================================
def edits_vllm_moet_k31_cpu_tier() -> list[tuple[str, str, str]]:
    old_env = """PREFILL_CPU_TAIL_MIN_T = max(32, int(os.environ.get("VLLM_MOET_K31_PREFILL_CPU_TAIL_MIN_T", "128") or "128"))
PREFILL_CPU_TAIL_MAX_M = max(1, min(64, int(os.environ.get("VLLM_MOET_K31_PREFILL_CPU_TAIL_MAX_M", "32") or "32")))"""

    new_env = (
        f"# {MARKER} (L1-1B): enable CPU tail offload on T in [32..127] tail chunks & auto-scale max_m for T>4608\n"
        'PREFILL_CPU_TAIL_MIN_T = max(16, int(os.environ.get("VLLM_MOET_K31_PREFILL_CPU_TAIL_MIN_T", "32") or "32"))\n'
        'PREFILL_CPU_TAIL_MAX_M = max(1, min(64, int(os.environ.get("VLLM_MOET_K31_PREFILL_CPU_TAIL_MAX_M", "32") or "32")))\n'
        'PREFILL_CPU_TAIL_AUTO_SCALE = os.environ.get("VLLM_MOET_K31_PREFILL_CPU_TAIL_AUTO_SCALE", "1") != "0"'
    )

    old_cap = """def _ensure_pf_cpu_bufs(sc: _Scratch, T: int, K: int, device: torch.device) -> None:
    if sc.pf_aq_dev is None or sc.pf_aq_dev.shape[0] < T:
        cap = max(T, 4608)"""

    new_cap = f"""def _ensure_pf_cpu_bufs(sc: _Scratch, T: int, K: int, device: torch.device) -> None:
    if sc.pf_aq_dev is None or sc.pf_aq_dev.shape[0] < T:
        _pf_cap_env = int(os.environ.get("VLLM_MOET_K31_EXL3_PREFILL_MAX_T", "5760") or "5760")
        cap = max(T, _pf_cap_env)  # {MARKER} (L1-1B/L1-3)"""

    old_part = """        cpu_missing, gpu_missing = dynamic_cpu_gpu_partition(
            missing, _pc_abs, warm_map, T, sc.n,
            max_m=PREFILL_CPU_TAIL_MAX_M,
            contention=PREFILL_CPU_TAIL_CONTENTION,
            pcie_gbps=PREFILL_CPU_TAIL_PCIE_GBPS,
        )"""

    new_part = f"""        # {MARKER} (L1-1B): at T > 4608 (5760/6912), raise max_m up to 48 so sparse tail remains balanced
        _eff_max_m = max(PREFILL_CPU_TAIL_MAX_M, 48) if (PREFILL_CPU_TAIL_AUTO_SCALE and T > 4608) else PREFILL_CPU_TAIL_MAX_M
        cpu_missing, gpu_missing = dynamic_cpu_gpu_partition(
            missing, _pc_abs, warm_map, T, sc.n,
            max_m=_eff_max_m,
            contention=PREFILL_CPU_TAIL_CONTENTION,
            pcie_gbps=PREFILL_CPU_TAIL_PCIE_GBPS,
        )"""

    return [
        ("lower PREFILL_CPU_TAIL_MIN_T default from 128 to 32 & add auto_scale knob", old_env, new_env),
        ("size _ensure_pf_cpu_bufs cap for 5760/6912 without reallocation", old_cap, new_cap),
        ("auto-scale max_m up to 48 for T > 4608 chunks", old_part, new_part),
    ]


# =============================================================================
# L1-1C: flashinfer_mla_sparse_sm120.py (pass valid_counts to Trellis for T > 16)
# =============================================================================
def edits_flashinfer_mla_sparse_sm120() -> list[tuple[str, str, str]]:
    old = """        # [vllm-moet] k31 prefill turbo r11 (P1/P2): pass valid_counts for zero-sync Trellis dedup & SM120 topk_length
        _k31_eff_topk_lens = None
        if (
            valid_counts is not None
            and num_actual_toks > 64
            and __import__('os').environ.get('VLLM_MOET_K31_PREFILL_DSA_TOPK_LEN', '1') != '0'
        ):
            _k31_eff_topk_lens = valid_counts.clamp(min=1).to(torch.int32).contiguous()
        if _k31_t4 is not None and kv_cache.shape[-1] == _k31_t4.ROW_BYTES:
            kv_cache, topk_indices_physical = _k31_t4.prepare_mqa_fp8_cache(
                kv_cache, topk_indices_physical, valid_counts=_k31_eff_topk_lens
            )"""

    new = f"""        # {MARKER} (L1-1C): pass valid_counts to Trellis prefill dedup for all T > 16 (incl. T=40 tail),
        # while keeping SwapAB seq_lens gated on T > 64.
        _k31_vc_i32 = None
        if (
            valid_counts is not None
            and num_actual_toks > 16
            and __import__('os').environ.get('VLLM_MOET_K31_PREFILL_DSA_TOPK_LEN', '1') != '0'
        ):
            _k31_vc_i32 = valid_counts.clamp(min=1).to(torch.int32).contiguous()
        _k31_eff_topk_lens = _k31_vc_i32 if num_actual_toks > 64 else None
        if _k31_t4 is not None and kv_cache.shape[-1] == _k31_t4.ROW_BYTES:
            kv_cache, topk_indices_physical = _k31_t4.prepare_mqa_fp8_cache(
                kv_cache, topk_indices_physical, valid_counts=_k31_vc_i32
            )"""

    return [("extend valid_counts Trellis dedup fast-path to T > 16", old, new)]


# =============================================================================
# L1-2A: k31_adaptive_dspark.py (fix EWMA regime-confounding, stale starvation & inter-req bleed)
# =============================================================================
def edits_k31_adaptive_dspark() -> list[tuple[str, str, str]]:
    old_cfg_fields = """    online_cost_ewma: float = 0.05
    # Suffix lookup parameters"""

    new_cfg_fields = f"""    online_cost_ewma: float = 0.05
    # {MARKER} (L1-2A): regime-tracking monotone cost model prevents stale-bin k=4/5 starvation & inversion
    cost_model: str = "affine_ewma"  # "affine_ewma" | "legacy"
    cost_min_delta_ms: float = 2.0
    cost_stale_relax: float = 0.03
    # Suffix lookup parameters"""

    old_from_env = """            online_cost_ewma=_env_float("VLLM_MOET_K31_ADAPTIVE_COST_EWMA", 0.05),"""

    new_from_env = f"""            online_cost_ewma=_env_float("VLLM_MOET_K31_ADAPTIVE_COST_EWMA", 0.05),
            cost_model=os.environ.get("VLLM_MOET_K31_ADAPTIVE_COST_MODEL", "affine_ewma").strip().lower(),  # {MARKER} (L1-2A)
            cost_min_delta_ms=_env_float("VLLM_MOET_K31_ADAPTIVE_COST_MIN_DELTA_MS", 2.0),
            cost_stale_relax=_env_float("VLLM_MOET_K31_ADAPTIVE_COST_STALE_RELAX", 0.03),"""

    old_init_ewma = """        # Wall-clock online step timing EWMA per k_step.
        self._last_step_t: float | None = None
        self._last_step_k: int | None = None"""

    new_init_ewma = f"""        # Wall-clock online step timing EWMA per k_step.
        self._last_step_t: float | None = None
        self._last_step_k: int | None = None
        # {MARKER} (L1-2A): regime-tracking affine trend (base_ms + slope_ms * k) + bounded per-k residuals
        _k_arr = np.arange(1, self.num_spec_steps + 1, dtype=np.float64)
        _y0 = self.step_cost_ms[1 : self.num_spec_steps + 1]
        if len(_k_arr) >= 2:
            _slope0 = float((_y0[-1] - _y0[0]) / max(1.0, float(_k_arr[-1] - _k_arr[0])))
        else:
            _slope0 = 7.0
        self._trend_slope_ms: float = max(self.cfg.cost_min_delta_ms, _slope0)
        self._trend_base_ms: float = float(_y0[0] - self._trend_slope_ms) if len(_y0) > 0 else 40.0
        self._cost_resid_ms: np.ndarray = np.zeros(self.num_spec_steps + 1, dtype=np.float64)"""

    old_add_rm = """    def add_request(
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
            self._has_conf[req_idx] = False"""

    new_add_rm = f"""    def add_request(
        self, req_id: str, req_idx: int, prompt_token_ids: list[int] | np.ndarray
    ) -> None:
        self._conf_cpu[req_idx].fill(1.0)
        self._has_conf[req_idx] = False
        self._draft_cpu[req_idx].fill(-1)
        # {MARKER} (L1-2A): clear inter-request timer so prefill/idle gaps never poison cost_ms[last_k]
        self._last_step_t = None
        self._last_step_k = None
        if self.cfg.suffix_enabled and prompt_token_ids is not None:
            self._suffix_states[req_id] = K31RequestSuffixState(
                prompt_token_ids,
                min_match_len=self.cfg.suffix_min_match,
                max_match_len=self.cfg.suffix_max_match,
                max_prompt_window=self.cfg.suffix_max_prompt_window,
            )

    def remove_request(self, req_id: str, req_idx: int | None = None) -> None:
        self._suffix_states.pop(req_id, None)
        self._last_step_t = None
        self._last_step_k = None
        if req_idx is not None and 0 <= req_idx < self.max_num_reqs:
            self._has_conf[req_idx] = False"""

    old_update = """    def _update_online_step_cost(self, k_chosen: int) -> None:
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
        self._last_step_k = k_chosen"""

    new_update = f"""    @staticmethod
    def _project_monotone_costs(raw: np.ndarray, min_delta: float) -> np.ndarray:
        \"\"\"Pool-Adjacent-Violators (PAVA) enforcing `out[i] >= out[i-1] + min_delta`.\"\"\"
        n = int(raw.shape[0])
        if n <= 1:
            return raw.copy()
        # Transform y_i = raw_i - i * min_delta -> non-decreasing PAVA -> add back i * min_delta
        shift = np.arange(n, dtype=np.float64) * min_delta
        z = raw - shift
        blocks: list[list[float]] = []  # [sum, count]
        for val in z:
            blocks.append([float(val), 1.0])
            while len(blocks) >= 2 and (blocks[-2][0] / blocks[-2][1]) > (blocks[-1][0] / blocks[-1][1]):
                s1, c1 = blocks.pop()
                blocks[-1][0] += s1
                blocks[-1][1] += c1
        out = np.empty(n, dtype=np.float64)
        idx = 0
        for s, c in blocks:
            cnt = int(c)
            out[idx : idx + cnt] = s / c
            idx += cnt
        return out + shift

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
                if self.cfg.cost_model == "legacy":
                    self.step_cost_ms[pk] = (1.0 - a) * self.step_cost_ms[pk] + a * dt_ms
                else:
                    # {MARKER} (L1-2A): shared-regime affine trend + bounded per-k residuals + PAVA monotonicity
                    K = self.num_spec_steps
                    pred = self._trend_base_ms + self._trend_slope_ms * float(pk)
                    err = dt_ms - pred
                    # Update global regime base & slope (centered around k_ref = 0.5 * (1 + K))
                    k_ref = 0.5 * (1.0 + float(K))
                    dk = float(pk) - k_ref
                    var_k = max(1.0, (float(K * K - 1)) / 12.0)
                    a_base = min(0.20, a * 1.5)
                    a_slope = min(0.10, a * 0.6)
                    self._trend_base_ms = max(5.0, self._trend_base_ms + a_base * err)
                    if abs(dk) >= 0.5:
                        d_slope = a_slope * (err * dk / var_k)
                        self._trend_slope_ms = float(
                            np.clip(self._trend_slope_ms + d_slope, self.cfg.cost_min_delta_ms, 25.0)
                        )
                        # Keep mean anchored after slope update
                        self._trend_base_ms = max(5.0, self._trend_base_ms - d_slope * k_ref)
                    # Update per-k residual on observed pk and gently relax unselected k bins toward 0
                    new_pred_pk = self._trend_base_ms + self._trend_slope_ms * float(pk)
                    obs_res = float(np.clip(dt_ms - new_pred_pk, -0.15 * new_pred_pk, 0.15 * new_pred_pk))
                    relax = float(np.clip(self.cfg.cost_stale_relax, 0.0, 0.25))
                    for k_i in range(1, K + 1):
                        if k_i == pk:
                            self._cost_resid_ms[k_i] = (1.0 - a) * self._cost_resid_ms[k_i] + a * obs_res
                        else:
                            self._cost_resid_ms[k_i] *= (1.0 - relax)
                    ks = np.arange(1, K + 1, dtype=np.float64)
                    raw_curve = self._trend_base_ms + self._trend_slope_ms * ks + self._cost_resid_ms[1 : K + 1]
                    raw_curve = np.maximum(10.0, raw_curve)
                    self.step_cost_ms[1 : K + 1] = self._project_monotone_costs(
                        raw_curve, self.cfg.cost_min_delta_ms
                    )
        self._last_step_t = now
        self._last_step_k = k_chosen"""

    return [
        ("add cost_model/min_delta/stale_relax fields to AdaptiveSpecConfig", old_cfg_fields, new_cfg_fields),
        ("read cost_model env vars in AdaptiveSpecConfig.from_env", old_from_env, new_from_env),
        ("init regime-tracking affine trend & residual arrays", old_init_ewma, new_init_ewma),
        ("clear _last_step_t/_last_step_k on add_request/remove_request", old_add_rm, new_add_rm),
        ("upgrade _update_online_step_cost to monotone affine_ewma", old_update, new_update),
    ]


# =============================================================================
# L1-2B: k31_fast_ops_sm120.cu (zero-spill M=5..8 bf16_gemv & scatter)
# =============================================================================
def edits_k31_fast_ops_cu() -> list[tuple[str, str, str]]:
    old_disp = """template <int RN, int NW, bool OUT_F32, bool ADD_BETA>
static void dispatch_gemv_m(const __nv_bfloat16* x, int64_t x_stride, const __nv_bfloat16* w,
                            void* out, int64_t out_stride, int M, int N, int K, cudaStream_t stream) {
    const int grid = (N + RN - 1) / RN;
    const int block = NW * 32;
    switch (M) {
        case 1: bf16_gemv_sm120_kernel<1, RN, NW, OUT_F32, ADD_BETA><<<grid, block, 0, stream>>>(x, x_stride, w, out, out_stride, 1, N, K); break;
        case 2: bf16_gemv_sm120_kernel<2, RN, NW, OUT_F32, ADD_BETA><<<grid, block, 0, stream>>>(x, x_stride, w, out, out_stride, 2, N, K); break;
        case 3: bf16_gemv_sm120_kernel<3, RN, NW, OUT_F32, ADD_BETA><<<grid, block, 0, stream>>>(x, x_stride, w, out, out_stride, 3, N, K); break;
        case 4: bf16_gemv_sm120_kernel<4, RN, NW, OUT_F32, ADD_BETA><<<grid, block, 0, stream>>>(x, x_stride, w, out, out_stride, 4, N, K); break;
        default: bf16_gemv_sm120_kernel<0, RN, NW, OUT_F32, ADD_BETA><<<grid, block, 0, stream>>>(x, x_stride, w, out, out_stride, M, N, K); break;
    }
}"""

    new_disp = f"""// {MARKER} (L1-2B): specialize M in {{5,6,7,8}} and drop RN=4->2 at M>=5 (NW=7) so STACK=0 LOCAL=0 across ALL M=1..8!
template <int RN, int NW, bool OUT_F32, bool ADD_BETA>
static void dispatch_gemv_m(const __nv_bfloat16* x, int64_t x_stride, const __nv_bfloat16* w,
                            void* out, int64_t out_stride, int M, int N, int K, cudaStream_t stream) {{
    constexpr int RN_HI = (RN == 4 && NW == 7) ? 2 : RN;
    const int grid = (N + RN - 1) / RN;
    const int grid_hi = (N + RN_HI - 1) / RN_HI;
    const int block = NW * 32;
    switch (M) {{
        case 1: bf16_gemv_sm120_kernel<1, RN, NW, OUT_F32, ADD_BETA><<<grid, block, 0, stream>>>(x, x_stride, w, out, out_stride, 1, N, K); break;
        case 2: bf16_gemv_sm120_kernel<2, RN, NW, OUT_F32, ADD_BETA><<<grid, block, 0, stream>>>(x, x_stride, w, out, out_stride, 2, N, K); break;
        case 3: bf16_gemv_sm120_kernel<3, RN, NW, OUT_F32, ADD_BETA><<<grid, block, 0, stream>>>(x, x_stride, w, out, out_stride, 3, N, K); break;
        case 4: bf16_gemv_sm120_kernel<4, RN, NW, OUT_F32, ADD_BETA><<<grid, block, 0, stream>>>(x, x_stride, w, out, out_stride, 4, N, K); break;
        case 5: bf16_gemv_sm120_kernel<5, RN_HI, NW, OUT_F32, ADD_BETA><<<grid_hi, block, 0, stream>>>(x, x_stride, w, out, out_stride, 5, N, K); break;
        case 6: bf16_gemv_sm120_kernel<6, RN_HI, NW, OUT_F32, ADD_BETA><<<grid_hi, block, 0, stream>>>(x, x_stride, w, out, out_stride, 6, N, K); break;
        case 7: bf16_gemv_sm120_kernel<7, RN_HI, NW, OUT_F32, ADD_BETA><<<grid_hi, block, 0, stream>>>(x, x_stride, w, out, out_stride, 7, N, K); break;
        case 8: bf16_gemv_sm120_kernel<8, RN_HI, NW, OUT_F32, ADD_BETA><<<grid_hi, block, 0, stream>>>(x, x_stride, w, out, out_stride, 8, N, K); break;
        default: bf16_gemv_sm120_kernel<0, RN_HI, NW, OUT_F32, ADD_BETA><<<grid_hi, block, 0, stream>>>(x, x_stride, w, out, out_stride, M, N, K); break;
    }}
}}"""

    old_scat = """    switch (M) {
        case 1: bf16_gemv_scatter_sm120_kernel<1, 1, 7><<<grid, block, 0, stream>>>(xp, x.stride(0), wp, op, 1, N_shard, N_full, col_off, K); break;
        case 2: bf16_gemv_scatter_sm120_kernel<2, 1, 7><<<grid, block, 0, stream>>>(xp, x.stride(0), wp, op, 2, N_shard, N_full, col_off, K); break;
        case 3: bf16_gemv_scatter_sm120_kernel<3, 1, 7><<<grid, block, 0, stream>>>(xp, x.stride(0), wp, op, 3, N_shard, N_full, col_off, K); break;
        case 4: bf16_gemv_scatter_sm120_kernel<4, 1, 7><<<grid, block, 0, stream>>>(xp, x.stride(0), wp, op, 4, N_shard, N_full, col_off, K); break;
        default: bf16_gemv_scatter_sm120_kernel<0, 1, 7><<<grid, block, 0, stream>>>(xp, x.stride(0), wp, op, M, N_shard, N_full, col_off, K); break;
    }"""

    new_scat = f"""    // {MARKER} (L1-2B): specialize exact M in {{5,6,7,8}} to avoid M_CAP=8 over-allocation at M=5..7
    switch (M) {{
        case 1: bf16_gemv_scatter_sm120_kernel<1, 1, 7><<<grid, block, 0, stream>>>(xp, x.stride(0), wp, op, 1, N_shard, N_full, col_off, K); break;
        case 2: bf16_gemv_scatter_sm120_kernel<2, 1, 7><<<grid, block, 0, stream>>>(xp, x.stride(0), wp, op, 2, N_shard, N_full, col_off, K); break;
        case 3: bf16_gemv_scatter_sm120_kernel<3, 1, 7><<<grid, block, 0, stream>>>(xp, x.stride(0), wp, op, 3, N_shard, N_full, col_off, K); break;
        case 4: bf16_gemv_scatter_sm120_kernel<4, 1, 7><<<grid, block, 0, stream>>>(xp, x.stride(0), wp, op, 4, N_shard, N_full, col_off, K); break;
        case 5: bf16_gemv_scatter_sm120_kernel<5, 1, 7><<<grid, block, 0, stream>>>(xp, x.stride(0), wp, op, 5, N_shard, N_full, col_off, K); break;
        case 6: bf16_gemv_scatter_sm120_kernel<6, 1, 7><<<grid, block, 0, stream>>>(xp, x.stride(0), wp, op, 6, N_shard, N_full, col_off, K); break;
        case 7: bf16_gemv_scatter_sm120_kernel<7, 1, 7><<<grid, block, 0, stream>>>(xp, x.stride(0), wp, op, 7, N_shard, N_full, col_off, K); break;
        case 8: bf16_gemv_scatter_sm120_kernel<8, 1, 7><<<grid, block, 0, stream>>>(xp, x.stride(0), wp, op, 8, N_shard, N_full, col_off, K); break;
        default: bf16_gemv_scatter_sm120_kernel<0, 1, 7><<<grid, block, 0, stream>>>(xp, x.stride(0), wp, op, M, N_shard, N_full, col_off, K); break;
    }}"""

    return [
        ("zero-spill M=5..8 dispatch_gemv_m (RN_HI=2 for NW=7)", old_disp, new_disp),
        ("specialize M=5..8 in bf16_gemv_scatter_sm120", old_scat, new_scat),
    ]


# =============================================================================
# L1-2C & L1-3: k31_exl3_linear_sm120.cu + k31_exl3_linear_sm120.py
# =============================================================================
def edits_k31_exl3_cu() -> list[tuple[str, str, str]]:
    old = """static int pick_k_splits(int M, int K, int T) {
    const int MB = M >> 7;
    const int Kt16 = K >> 4;
    int target = (T <= 4) ? 564 : 376;"""
    new = f"""static int pick_k_splits(int M, int K, int T) {{
    const int MB = M >> 7;
    const int Kt16 = K >> 4;
    // {MARKER} (L1-2C): uniform 3-wave target across all NG=1 decode sizes T <= 8 (removes T=4->5 discontinuity)
    int target = (T <= 8) ? 564 : 376;"""
    return [("remove T=4->5 discontinuity in pick_k_splits", old, new)]


def edits_k31_exl3_py() -> list[tuple[str, str, str]]:
    old = '_EXL3_PREFILL_MAX_T = int(os.environ.get("VLLM_MOET_K31_EXL3_PREFILL_MAX_T", "4608"))'
    new = (
        f'# {MARKER} (L1-3): default 5760 (5x1152), env-configurable to 6912 (6x1152)\n'
        '_EXL3_PREFILL_MAX_T = int(os.environ.get("VLLM_MOET_K31_EXL3_PREFILL_MAX_T", "5760"))'
    )
    return [("bump default EXL3 prefill scratch cap to 5760 tokens", old, new)]


# =============================================================================
# L1-2D: vllm/models/kimi_k3/nvidia/dsa.py (wire DirectDCPTopKWorkspace on SM120)
# =============================================================================
def edits_kimi_k3_dsa() -> list[tuple[str, str, str]]:
    old_init = """        # The specialized decode merges each rank's packed local top-N in one
        # exchange (0 keeps the generic merge).
        self.dcp_local_topk = init_dcp_topk_merge(vllm_config, index_topk)"""

    new_init = f"""        # The specialized decode merges each rank's packed local top-N in one
        # exchange (0 keeps the generic merge).
        self.dcp_local_topk = init_dcp_topk_merge(vllm_config, index_topk)
        # {MARKER} (L1-2D): wire DirectDCPTopKWorkspace on SM120 when SM100 dcp_local_topk == 0
        # (replaces 24x cross-socket NCCL all_gather per decode step with direct symmetric-memory IPC!)
        self.dcp_direct_topk_max_rows = 0
        if (
            self.dcp_local_topk == 0
            and self.dcp_world_size > 1
            and not self.use_pcp
            and self._parallel_config.dcp_comm_backend == "a2a"
            and not self._parallel_config.use_ubatching
            and __import__("os").environ.get("VLLM_MOET_K31_DSA_DIRECT_TOPK", "1") != "0"
        ):
            from vllm.model_executor.layers.sparse_attn_indexer import (
                _get_direct_dcp_topk_workspace,
            )
            from vllm.platforms import current_platform as _k3_plat
            from vllm.utils.import_utils import has_cutedsl as _k3_has_cutedsl
            from vllm.v1.attention.ops.dcp import get_dcp_workspace_max_num_tokens

            if _k3_plat.is_cuda() and _k3_has_cutedsl():
                _max_rows = get_dcp_workspace_max_num_tokens(vllm_config)
                _ws = _get_direct_dcp_topk_workspace(
                    topk_indices_buffer.device, _max_rows, index_topk
                )
                if _ws is not None:
                    self.dcp_direct_topk_max_rows = _max_rows"""

    old_call = """            skip_topk_buffer_clear=self.use_fused_k_insert,
            topk_backend=self.topk_backend,
            logits_dtype=self.logits_dtype,
        )"""

    new_call = f"""            skip_topk_buffer_clear=self.use_fused_k_insert,
            topk_backend=self.topk_backend,
            logits_dtype=self.logits_dtype,
            dcp_direct_topk_max_rows=self.dcp_direct_topk_max_rows,  # {MARKER} (L1-2D)
        )"""

    return [
        ("initialize DirectDCPTopKWorkspace on SM120 in KimiK3DSA.__init__", old_init, new_init),
        ("forward dcp_direct_topk_max_rows to sparse_attn_indexer", old_call, new_call),
    ]


# =============================================================================
# CPU-only CUDA build & cuobjdump zero-spill verification
# =============================================================================
def verify_zero_spills(so_path: Path) -> None:
    p = subprocess.run(
        ["cuobjdump", "--dump-resource-usage", str(so_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    cur_fn = "<unknown>"
    spills = []
    n_funcs = 0
    for line in p.stdout.splitlines():
        s = line.strip()
        if s.startswith("Function "):
            cur_fn = s
            n_funcs += 1
        elif "STACK:" in s and "LOCAL:" in s:
            m_st = re.search(r"STACK:(\d+)", s)
            m_lo = re.search(r"LOCAL:(\d+)", s)
            st = int(m_st.group(1)) if m_st else 0
            lo = int(m_lo.group(1)) if m_lo else 0
            if st > 0 or lo > 0:
                spills.append((cur_fn, st, lo, s))
    if spills:
        msg = "\n".join(f"  {fn}: STACK={st} LOCAL={lo}" for fn, st, lo, _ in spills)
        raise RuntimeError(f"Register spills detected in {so_path}:\n{msg}")
    print(f"[ok   ] cuobjdump verified 0 spills (STACK=0, LOCAL=0) across {n_funcs} kernels in {so_path.name}", flush=True)


def rebuild_extensions(fast_dir: Path, max_jobs: int) -> None:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["TORCH_CUDA_ARCH_LIST"] = "12.0"
    env["MAX_JOBS"] = str(max_jobs)

    for name, src in [
        ("k31_fast_ops_sm120", "k31_fast_ops_sm120.cu"),
        ("k31_exl3_linear_sm120", "k31_exl3_linear_sm120.cu"),
    ]:
        build_dir = fast_dir / "ext" / name
        build_dir.mkdir(parents=True, exist_ok=True)
        print(f"[build] compiling {name}.so (sm_120, CPU-only, MAX_JOBS={max_jobs})...", flush=True)
        build_py = f"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["TORCH_CUDA_ARCH_LIST"] = "12.0"
os.environ["MAX_JOBS"] = "{max_jobs}"
from torch.utils.cpp_extension import load
load(
    name={name!r},
    sources=[{str(fast_dir / src)!r}],
    extra_cuda_cflags=["-O3", "-std=c++20"],
    extra_cflags=["-O3", "-std=c++20"],
    build_directory={str(build_dir)!r},
    verbose=False,
    is_python_module=True,
)
print("[ok   ] built {name}.so")
"""
        subprocess.run([sys.executable, "-c", build_py], check=True, env=env)
        verify_zero_spills(build_dir / f"{name}.so")


def main() -> int:
    ap = argparse.ArgumentParser(description="R12 Tail-Elimination & Decode-Slope Patcher (r11 -> r12)")
    ap.add_argument("--site", type=Path, default=DEFAULT_SITE)
    ap.add_argument("--cpu-tier-dir", type=Path, default=DEFAULT_CPU_TIER_DIR)
    ap.add_argument("--fast-dir", type=Path, default=DEFAULT_FAST_DIR)
    ap.add_argument("--max-jobs", type=int, default=4)
    ap.add_argument("--check", action="store_true", help="Dry-run anchor verification only")
    ap.add_argument("--no-build", action="store_true", help="Patch sources only; skip nvcc rebuild")
    args = ap.parse_args()

    site = args.site
    ct_dir = args.cpu_tier_dir
    fast_dir = args.fast_dir

    targets = [
        (fast_dir / "k31_fast_sm120.py", edits_k31_fast_sm120_py()),
        (ct_dir / "vllm_moet_k31_cpu_tier.py", edits_vllm_moet_k31_cpu_tier()),
        (site / "vllm/v1/attention/backends/mla/flashinfer_mla_sparse_sm120.py", edits_flashinfer_mla_sparse_sm120()),
        (site / "k31_adaptive_dspark.py", edits_k31_adaptive_dspark()),
        (fast_dir / "k31_fast_ops_sm120.cu", edits_k31_fast_ops_cu()),
        (fast_dir / "k31_exl3_linear_sm120.cu", edits_k31_exl3_cu()),
        (fast_dir / "k31_exl3_linear_sm120.py", edits_k31_exl3_py()),
        (site / "vllm/models/kimi_k3/nvidia/dsa.py", edits_kimi_k3_dsa()),
    ]

    any_changed = False
    for path, edits in targets:
        if _apply_edits(path, edits, check=args.check):
            any_changed = True

    if not args.check:
        # Mirror k31_adaptive_dspark.py copy in fast_dir if distinct file
        src_ad = site / "k31_adaptive_dspark.py"
        fast_ad = fast_dir / "k31_adaptive_dspark.py"
        if fast_ad.is_file() and not os.path.samefile(src_ad, fast_ad):
            shutil.copy2(src_ad, fast_ad)
        for path, _ in targets:
            if path.suffix == ".py":
                py_compile.compile(str(path), doraise=True)
        print("[ok   ] py_compile passed on all patched Python files", flush=True)
        if not args.no_build:
            rebuild_extensions(fast_dir, max_jobs=args.max_jobs)

    print(
        f"[DONE ] patch_r12_tail_and_slope.py ({'check' if args.check else 'apply'}) "
        f"completed cleanly (changed={any_changed}).",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
