#!/usr/bin/env python3
"""Exact Maintenance-Window Prefill Profiler for Kimi-K3.1-Pro + DSpark (`r10` / `r11`).

Two operating modes:
  1. **Engine Hook Mode (`VLLM_MOET_K31_PREFILL_PROFILE=1`):**
     Drop-in low-overhead CUDA-event profiler extending `k31_step_profile.py`.
     Records per-subsystem GPU elapsed ms with CUDA events (NO per-module
     `torch.cuda.synchronize()` distortion!) + host wall time + host-sync bubble
     detection across all 11 K3.1 prefill subsystems:
       - `exl3_dense`            (628 target + 26 draft EXL3 6-bpw linears)
       - `kda_prefill`           (69x KDA: conv1d + FlashKDA + o_norm)
       - `dsa_indexer`           (24x DSA indexer: MXFP4 q/k + logits + topk + DCP merge)
       - `dsa_trellis_prep`      (24x prepare_mqa_fp8_cache: dedup + expand)
       - `dsa_mla_kernel`        (24x FlashInfer SM120 sparse MLA SwapAB kernel)
       - `dsa_dcp_a2a`           (24x DCP W_UV + all_to_all + LSE combine)
       - `trellis4_encode`       (24 target + 5 draft Trellis-4 Viterbi KV encode)
       - `resident_moe`          (92x b12x resident MoE + w4a16_topk_sum FP32)
       - `streamed_moe`          (92x cpu_tier on_apply_end: stage+repack+scratch+warm+cpu_tail)
       - `nccl_tp_collectives`   (93 Attn AR 7168, 92 Down AG 3584, 92 Latent AR 3584, 92 Up AR 7168)
       - `attn_res_and_other`    (186x attn_res, DSpark context_proj, offload store, host bubbles)

  2. **Standalone Maintenance-Window Mode (`--bench-nccl`, `--print-cmd`, `--self-test`):**
     - `--bench-nccl`    : Sweeps NCCL env configs (`NCCL_P2P_LEVEL=SYS|PHB|PXB|PIX`,
                           `NCCL_ALGO`, `NCCL_MIN_NCHANNELS`, `NCCL_BUFFSIZE`) on exact K3.1
                           TP8/DCP8 prefill shapes (`T = 3456, 4096, 4608`). Refuses to run
                           while live `k31-hybrid` is active unless `--force` is passed.
     - `--print-cmd`     : Prints exact maintenance-window launch commands to capture a clean
                           1-chunk prefill profile at `T = 3456 / 4096 / 4608`.
     - `--self-test`     : CPU-only verification of hook logic, JSON schema, and report formatting
                           (zero GPU/CUDA usage).
"""
from __future__ import annotations

import argparse
import contextlib
import functools
import json
import os
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any


SUBSYSTEM_ORDER = [
    "streamed_moe",
    "nccl_tp_ar_7168",
    "nccl_tp_ar_3584",
    "nccl_tp_ag_down",
    "nccl_dcp_topk_ag",
    "nccl_dcp_mla_a2a",
    "dsa_mla_kernel",
    "dsa_trellis_prep",
    "dsa_indexer_compute",
    "dsa_dcp_stable_topk",
    "resident_moe",
    "kda_prefill",
    "exl3_dense",
    "trellis4_encode",
    "attn_res",
    "dspark_context_kv",
    "kv_offload_store",
]


class EventBucket:
    """Stores pending `(ev_start, ev_end, cpu_s)` intervals for one subsystem."""

    __slots__ = ("pending", "gpu_ms", "cpu_ms", "calls", "extra_bytes")

    def __init__(self) -> None:
        self.pending: list[tuple[Any, Any]] = []
        self.gpu_ms: float = 0.0
        self.cpu_ms: float = 0.0
        self.calls: int = 0
        self.extra_bytes: int = 0

    def record_cpu(self, dt_s: float, nbytes: int = 0) -> None:
        self.cpu_ms += dt_s * 1e3
        self.calls += 1
        self.extra_bytes += nbytes

    def flush(self) -> None:
        for ev0, ev1 in self.pending:
            self.gpu_ms += float(ev0.elapsed_time(ev1))
        self.pending.clear()


class PrefillTurboProfiler:
    """Low-overhead CUDA-event per-subsystem profiler for K3.1 prefill chunks."""

    def __init__(
        self,
        min_tokens: int = 128,
        sync_mode: bool = False,
        out_path: str | None = None,
        rank: int = 0,
        max_reports: int = 20,
    ) -> None:
        self.min_tokens = int(min_tokens)
        self.sync_mode = bool(sync_mode)
        self.out_path = out_path
        self.rank = int(rank)
        self.max_reports = int(max_reports)
        self.reports = 0
        self.active = False
        self.step_tokens = 0
        self.step_wall_t0 = 0.0
        self.step_ev0 = None
        self.step_ev1 = None
        self.buckets: dict[str, EventBucket] = defaultdict(EventBucket)
        self.host_syncs: dict[str, int] = defaultdict(int)
        self._installed_restorers: list[Any] = []
        self.last_report: dict[str, Any] | None = None

    def _cuda_ready(self) -> bool:
        try:
            import torch
            return torch.cuda.is_available() and not torch.cuda.is_current_stream_capturing()
        except Exception:
            return False

    def begin_step(self) -> None:
        self.buckets.clear()
        self.host_syncs.clear()
        self.step_tokens = 0
        self.active = True
        if self._cuda_ready():
            import torch
            if self.sync_mode:
                torch.cuda.synchronize()
            self.step_ev0 = torch.cuda.Event(enable_timing=True)
            self.step_ev1 = torch.cuda.Event(enable_timing=True)
            self.step_ev0.record()
        self.step_wall_t0 = time.perf_counter()

    def note_tokens(self, n: int) -> None:
        if self.active and n > self.step_tokens:
            self.step_tokens = int(n)

    def note_host_sync(self, site: str) -> None:
        if self.active:
            self.host_syncs[site] += 1

    @contextlib.contextmanager
    def scope(self, name: str, nbytes: int = 0):
        if not self.active:
            yield
            return
        use_cuda = self._cuda_ready()
        ev0 = ev1 = None
        if use_cuda:
            import torch
            if self.sync_mode:
                torch.cuda.synchronize()
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
        t0 = time.perf_counter()
        try:
            yield
        finally:
            dt = time.perf_counter() - t0
            b = self.buckets[name]
            b.record_cpu(dt, nbytes=nbytes)
            if use_cuda and ev0 is not None and ev1 is not None:
                import torch
                ev1.record()
                if self.sync_mode:
                    torch.cuda.synchronize()
                b.pending.append((ev0, ev1))

    def end_step(self) -> dict[str, Any] | None:
        if not self.active:
            return None
        self.active = False
        gpu_step_ms = 0.0
        if self._cuda_ready() and self.step_ev0 is not None and self.step_ev1 is not None:
            import torch
            self.step_ev1.record()
            torch.cuda.synchronize()
            gpu_step_ms = float(self.step_ev0.elapsed_time(self.step_ev1))
            for b in self.buckets.values():
                b.flush()
        wall_ms = (time.perf_counter() - self.step_wall_t0) * 1e3
        if self.step_tokens < self.min_tokens or self.reports >= self.max_reports:
            return None
        self.reports += 1

        subsystems: dict[str, dict[str, Any]] = {}
        accounted_gpu_ms = 0.0
        for name, b in self.buckets.items():
            eff_ms = b.gpu_ms if b.gpu_ms > 0.0 else b.cpu_ms
            accounted_gpu_ms += eff_ms
            subsystems[name] = {
                "gpu_ms": round(b.gpu_ms, 2),
                "cpu_ms": round(b.cpu_ms, 2),
                "calls": b.calls,
                "ms_per_call": round(eff_ms / max(1, b.calls), 3),
                "bytes": b.extra_bytes,
                "gbps": round((b.extra_bytes / (eff_ms * 1e6)), 2) if (b.extra_bytes > 0 and eff_ms > 0) else None,
            }

        unaccounted_ms = max(0.0, wall_ms - accounted_gpu_ms)
        host_bubble_ms = max(0.0, wall_ms - gpu_step_ms) if gpu_step_ms > 0 else 0.0
        report = {
            "rank": self.rank,
            "report_idx": self.reports,
            "tokens": self.step_tokens,
            "sync_mode": self.sync_mode,
            "wall_ms": round(wall_ms, 2),
            "gpu_span_ms": round(gpu_step_ms, 2),
            "tok_per_s": round(self.step_tokens / max(1e-6, wall_ms * 1e-3), 2),
            "ms_per_tok": round(wall_ms / max(1, self.step_tokens), 4),
            "accounted_sum_ms": round(accounted_gpu_ms, 2),
            "unaccounted_or_overlap_ms": round(wall_ms - accounted_gpu_ms, 2),
            "host_bubble_ms": round(host_bubble_ms, 2),
            "host_sync_counts": dict(self.host_syncs),
            "subsystems": subsystems,
        }
        self.last_report = report
        if self.rank == 0:
            self._emit_report(report)
        return report

    def _emit_report(self, report: dict[str, Any]) -> None:
        wall = max(1e-6, report["wall_ms"])
        lines = [
            f"[prefill-profile] rank={report['rank']} chunk #{report['report_idx']} "
            f"T={report['tokens']} wall={report['wall_ms']:.1f}ms "
            f"(gpu_span={report['gpu_span_ms']:.1f}ms, {report['tok_per_s']:.1f} tok/s, "
            f"{report['ms_per_tok']:.3f} ms/tok, sync={report['sync_mode']})"
        ]
        ordered = sorted(
            report["subsystems"].items(),
            key=lambda kv: -(kv[1]["gpu_ms"] if kv[1]["gpu_ms"] > 0 else kv[1]["cpu_ms"]),
        )
        for name, info in ordered:
            ms = info["gpu_ms"] if info["gpu_ms"] > 0 else info["cpu_ms"]
            pct = 100.0 * ms / wall
            extra = f" ({info['gbps']:.1f} GB/s)" if info["gbps"] is not None else ""
            lines.append(
                f"  {name:24s}: {ms:8.2f} ms ({pct:5.1f}%) | {info['calls']:4d} calls "
                f"| {info['ms_per_call']:6.3f} ms/call{extra}"
            )
        lines.append(
            f"  {'host_bubble':24s}: {report['host_bubble_ms']:8.2f} ms "
            f"| syncs={report['host_sync_counts']}"
        )
        print("\n".join(lines), flush=True)
        if self.out_path:
            out = Path(self.out_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            with out.open("a", encoding="utf-8") as f:
                f.write(json.dumps(report) + "\n")

    def _wrap_attr(self, obj: Any, attr: str, wrapper_fn) -> None:
        orig = getattr(obj, attr)
        setattr(obj, attr, wrapper_fn(orig))
        self._installed_restorers.append((obj, attr, orig))

    def uninstall(self) -> None:
        for obj, attr, orig in reversed(self._installed_restorers):
            setattr(obj, attr, orig)
        self._installed_restorers.clear()

    def install(self) -> list[str]:
        """Monkey-patch all 11 K3.1 prefill subsystems cleanly (reversible via `uninstall()`)."""
        hooked: list[str] = []
        prof = self

        # 1. CPU-tier hooks (step begin/end, resident MoE, streamed MoE)
        try:
            import vllm_moet_k31_cpu_tier as ct

            def wrap_before(orig):
                @functools.wraps(orig)
                def _fn(*a, **kw):
                    prof.begin_step()
                    return orig(*a, **kw)
                return _fn

            def wrap_after(orig):
                @functools.wraps(orig)
                def _fn(*a, **kw):
                    try:
                        return orig(*a, **kw)
                    finally:
                        prof.end_step()
                return _fn

            def wrap_on_apply(orig):
                @functools.wraps(orig)
                def _fn(experts_impl, hidden_states, topk_ids, topk_weights):
                    T = int(hidden_states.shape[0])
                    prof.note_tokens(T)
                    if prof.active and T >= prof.min_tokens and prof._cuda_ready():
                        import torch
                        ev = torch.cuda.Event(enable_timing=True)
                        ev.record()
                        ct.S.ctx._prof_res_ev0 = ev
                        ct.S.ctx._prof_res_t0 = time.perf_counter()
                    return orig(experts_impl, hidden_states, topk_ids, topk_weights)
                return _fn

            def wrap_on_apply_end(orig):
                @functools.wraps(orig)
                def _fn(*a, **kw):
                    ev0 = getattr(ct.S.ctx, "_prof_res_ev0", None)
                    t0 = getattr(ct.S.ctx, "_prof_res_t0", None)
                    ct.S.ctx._prof_res_ev0 = None
                    if ev0 is not None and prof.active and prof._cuda_ready():
                        import torch
                        ev1 = torch.cuda.Event(enable_timing=True)
                        ev1.record()
                        b = prof.buckets["resident_moe"]
                        b.record_cpu(time.perf_counter() - (t0 or time.perf_counter()))
                        b.pending.append((ev0, ev1))
                    with prof.scope("streamed_moe"):
                        prof.note_host_sync("cpu_tier.hist_ev")
                        return orig(*a, **kw)
                return _fn

            self._wrap_attr(ct, "runner_before_step", wrap_before)
            self._wrap_attr(ct, "runner_after_step", wrap_after)
            self._wrap_attr(ct, "on_apply", wrap_on_apply)
            self._wrap_attr(ct, "on_apply_end", wrap_on_apply_end)
            hooked.append("cpu_tier")
        except Exception:
            pass

        # 2. EXL3 6-bpw dense linears
        try:
            import k31_exl3_linear_sm120 as exl3

            def wrap_exl3(orig):
                @functools.wraps(orig)
                def _fn(*a, **kw):
                    with prof.scope("exl3_dense"):
                        return orig(*a, **kw)
                return _fn

            self._wrap_attr(exl3, "exl3_linear_into", wrap_exl3)
            hooked.append("exl3_dense")
        except Exception:
            pass

        # 3. Trellis-4 KV encode & prepare_mqa_fp8_cache
        try:
            import k31_trellis_kv_sm120 as t4

            def wrap_t4_enc(orig):
                @functools.wraps(orig)
                def _fn(*a, **kw):
                    with prof.scope("trellis4_encode"):
                        return orig(*a, **kw)
                return _fn

            def wrap_t4_prep(orig):
                @functools.wraps(orig)
                def _fn(*a, **kw):
                    with prof.scope("dsa_trellis_prep"):
                        prof.note_host_sync("trellis.prepare_mqa")
                        return orig(*a, **kw)
                return _fn

            self._wrap_attr(t4, "trellis_encode_insert", wrap_t4_enc)
            self._wrap_attr(t4, "prepare_mqa_fp8_cache", wrap_t4_prep)
            hooked.append("trellis4")
        except Exception:
            pass

        # 4. FlashInfer SM120 sparse MLA kernel
        try:
            from vllm.v1.attention.backends.mla import flashinfer_mla_sparse_sm120 as fi_sm120

            def wrap_mqa(orig):
                @functools.wraps(orig)
                def _fn(*a, **kw):
                    with prof.scope("dsa_mla_kernel"):
                        return orig(*a, **kw)
                return _fn

            self._wrap_attr(fi_sm120.FlashInferMLASparseSM120Impl, "_run_mqa_kernel_ex", wrap_mqa)
            hooked.append("dsa_mla")
        except Exception:
            pass

        # 5. KDA prefill
        try:
            from vllm.models.kimi_k3.nvidia import kda as kda_mod

            def wrap_kda(orig):
                @functools.wraps(orig)
                def _fn(*a, **kw):
                    with prof.scope("kda_prefill"):
                        return orig(*a, **kw)
                return _fn

            self._wrap_attr(kda_mod, "_flashkda_prefill", wrap_kda)
            hooked.append("kda_prefill")
        except Exception:
            pass

        # 6. DSA Indexer + DCP topk merge
        try:
            from vllm.model_executor.layers import sparse_attn_indexer as sai
            from vllm.model_executor.kernels.attention.dsa import dcp_indexer_cutedsl as dcp_idx

            def wrap_sai(orig):
                @functools.wraps(orig)
                def _fn(*a, **kw):
                    with prof.scope("dsa_indexer_compute"):
                        return orig(*a, **kw)
                return _fn

            def wrap_st(orig):
                @functools.wraps(orig)
                def _fn(*a, **kw):
                    with prof.scope("dsa_dcp_stable_topk"):
                        return orig(*a, **kw)
                return _fn

            self._wrap_attr(sai, "sparse_attn_indexer", wrap_sai)
            self._wrap_attr(dcp_idx, "stable_topk_from_gathered_candidates_cutedsl", wrap_st)
            hooked.append("dsa_indexer")
        except Exception:
            pass

        # 7. DCP MLA A2A combine
        try:
            from vllm.v1.attention.ops import dcp as dcp_mod

            def wrap_a2a(orig):
                @functools.wraps(orig)
                def _fn(cp_attn_out, *a, **kw):
                    nb = int(cp_attn_out.numel() * cp_attn_out.element_size())
                    with prof.scope("nccl_dcp_mla_a2a", nbytes=nb):
                        return orig(cp_attn_out, *a, **kw)
                return _fn

            self._wrap_attr(dcp_mod, "dcp_a2a_lse_reduce", wrap_a2a)
            hooked.append("dcp_a2a")
        except Exception:
            pass

        # 8. TP8 & DCP8 NCCL AllReduce / AllGather
        try:
            from vllm.distributed.parallel_state import GroupCoordinator

            def wrap_ar(orig):
                @functools.wraps(orig)
                def _fn(group, inp):
                    w = int(inp.shape[-1]) if inp.ndim >= 2 else 0
                    nb = int(inp.numel() * inp.element_size())
                    bucket = "nccl_tp_ar_7168" if w == 7168 else ("nccl_tp_ar_3584" if w == 3584 else "nccl_tp_ar_other")
                    with prof.scope(bucket, nbytes=nb):
                        return orig(group, inp)
                return _fn

            def wrap_ag(orig):
                @functools.wraps(orig)
                def _fn(group, inp, dim=-1):
                    nb = int(inp.numel() * inp.element_size() * getattr(group, "world_size", 1))
                    is_topk = (inp.ndim == 3 and inp.shape[-1] == 2)
                    bucket = "nccl_dcp_topk_ag" if is_topk else "nccl_tp_ag_down"
                    with prof.scope(bucket, nbytes=nb):
                        return orig(group, inp, dim=dim)
                return _fn

            self._wrap_attr(GroupCoordinator, "all_reduce", wrap_ar)
            self._wrap_attr(GroupCoordinator, "all_gather", wrap_ag)
            hooked.append("nccl_tp_dcp")
        except Exception:
            pass

        # 9. AttnRes
        try:
            import k31_fast_sm120 as kf

            def wrap_ar_res(orig):
                @functools.wraps(orig)
                def _fn(*a, **kw):
                    with prof.scope("attn_res"):
                        return orig(*a, **kw)
                return _fn

            self._wrap_attr(kf, "try_attn_res", wrap_ar_res)
            hooked.append("attn_res")
        except Exception:
            pass

        # 10. DSpark context KV precompute
        try:
            from vllm.models.kimi_k3.nvidia import dspark_mla

            def wrap_ctx(orig):
                @functools.wraps(orig)
                def _fn(*a, **kw):
                    with prof.scope("dspark_context_kv"):
                        return orig(*a, **kw)
                return _fn

            self._wrap_attr(dspark_mla.K3DSparkModel, "precompute_and_store_context_kv", wrap_ctx)
            hooked.append("dspark_context_kv")
        except Exception:
            pass

        # 11. Compact KV Offload store
        try:
            import k31_compact_kv_offload as kvo

            def wrap_store(orig):
                @functools.wraps(orig)
                def _fn(*a, **kw):
                    with prof.scope("kv_offload_store"):
                        prof.note_host_sync("kv_offload.store_sync")
                        return orig(*a, **kw)
                return _fn

            self._wrap_attr(kvo.K31CompactOffloadingWorker, "submit_store", wrap_store)
            hooked.append("kv_offload_store")
        except Exception:
            pass

        return hooked


def install_prefill_profiler_if_enabled(rank: int = 0) -> PrefillTurboProfiler | None:
    """Auto-hook entrypoint when `VLLM_MOET_K31_PREFILL_PROFILE=1` is set in maintenance window."""
    if os.environ.get("VLLM_MOET_K31_PREFILL_PROFILE", "0") != "1":
        return None
    prof = PrefillTurboProfiler(
        min_tokens=int(os.environ.get("VLLM_MOET_K31_PREFILL_PROFILE_MIN_T", "128")),
        sync_mode=os.environ.get("VLLM_MOET_K31_PREFILL_PROFILE_SYNC", "0") == "1",
        out_path=os.environ.get("VLLM_MOET_K31_PREFILL_PROFILE_OUT", "/tmp/prefill_profile_r10.jsonl"),
        rank=rank,
    )
    hooked = prof.install()
    if rank == 0:
        print(f"[prefill-profile] installed hooks: {hooked}", flush=True)
    return prof


# ---------------------------------------------------------------------------
# Maintenance-Window Standalone 8-GPU NCCL Prefill Collective Sweep
# ---------------------------------------------------------------------------
def _assert_live_container_stopped(force: bool) -> None:
    if force:
        return
    try:
        out = subprocess.check_output(["docker", "ps", "--format", "{{.Names}}"], text=True, stderr=subprocess.DEVNULL)
        if "k31-hybrid" in out.splitlines():
            raise SystemExit(
                "SAFETY REFUSAL: live container 'k31-hybrid' is running! "
                "Run --bench-nccl ONLY during an offline maintenance window (or pass --force)."
            )
    except FileNotFoundError:
        pass


def _nccl_worker(rank: int, world: int, init_method: str, token_counts: list[int], reps: int, q) -> None:
    import torch
    import torch.distributed as dist

    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", init_method=init_method, world_size=world, rank=rank)
    results = []
    for T in token_counts:
        cases = [
            ("tp_ar_7168", "ar", (T, 7168), torch.bfloat16, 93 + 92 + 1),
            ("tp_ar_3584", "ar", (T, 3584), torch.bfloat16, 92),
            ("tp_ag_down", "ag", (T, 448), torch.bfloat16, 92),
            ("dcp_topk_ag_2048", "ag", (T, 2048, 2), torch.float32, 24),
            ("dcp_topk_ag_512", "ag", (T, 512, 2), torch.float32, 24),
            ("dcp_mla_a2a", "a2a", (world, T, 12, 130), torch.bfloat16, 24),
        ]
        for name, kind, shape, dtype, count in cases:
            x = torch.randn(shape, device="cuda", dtype=dtype)
            if kind == "ag":
                out_t = torch.empty((world * shape[0], *shape[1:]), device="cuda", dtype=dtype)
            elif kind == "a2a":
                out_t = torch.empty_like(x)
            else:
                out_t = None
            for _ in range(3):
                if kind == "ar":
                    dist.all_reduce(x)
                elif kind == "ag":
                    dist.all_gather_into_tensor(out_t, x)
                else:
                    dist.all_to_all_single(out_t.view(-1), x.view(-1))
            torch.cuda.synchronize()
            dist.barrier()
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            times = []
            for _ in range(reps):
                dist.barrier()
                ev0.record()
                if kind == "ar":
                    dist.all_reduce(x)
                elif kind == "ag":
                    dist.all_gather_into_tensor(out_t, x)
                else:
                    dist.all_to_all_single(out_t.view(-1), x.view(-1))
                ev1.record()
                torch.cuda.synchronize()
                times.append(ev0.elapsed_time(ev1))
            med_ms = sorted(times)[len(times) // 2]
            best_ms = min(times)
            if kind == "ar":
                logical_bytes = x.numel() * x.element_size()
                wire_bytes = logical_bytes * 2 * (world - 1) / world
            elif kind == "ag":
                logical_bytes = out_t.numel() * out_t.element_size()
                wire_bytes = logical_bytes * (world - 1) / world
            else:
                logical_bytes = x.numel() * x.element_size()
                wire_bytes = logical_bytes * (world - 1) / world
            results.append((T, name, kind, count, logical_bytes, wire_bytes, med_ms, best_ms))
    q.put((rank, results))
    dist.destroy_process_group()


def run_nccl_bench(token_counts: list[int], reps: int, force: bool) -> int:
    _assert_live_container_stopped(force)
    import torch
    import torch.multiprocessing as mp

    world = torch.cuda.device_count()
    if world < 2:
        print(f"Need >=2 GPUs for --bench-nccl (found {world}).", file=sys.stderr)
        return 2
    init_method = "file://" + os.path.join(tempfile.mkdtemp(prefix="k31_nccl_"), "store")
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [ctx.Process(target=_nccl_worker, args=(r, world, init_method, token_counts, reps, q)) for r in range(world)]
    for p in procs:
        p.start()
    per_rank = dict(q.get(timeout=600) for _ in procs)
    for p in procs:
        p.join(timeout=60)
    nccl_env = " ".join(f"{k}={v}" for k, v in sorted(os.environ.items()) if k.startswith("NCCL_")) or "NCCL defaults"
    print(f"=== K3.1 Prefill Collective Bench (world={world}, {nccl_env}) ===")
    n_cases = len(per_rank[0])
    by_T_ms: dict[int, float] = defaultdict(float)
    for idx in range(n_cases):
        T, name, kind, count, lbytes, wbytes, _, _ = per_rank[0][idx]
        med_ms = max(per_rank[r][idx][6] for r in range(world))
        best_ms = max(per_rank[r][idx][7] for r in range(world))
        bus_gbps = (wbytes / (med_ms * 1e6))
        chunk_ms = med_ms * count
        if name != "dcp_topk_ag_512":
            by_T_ms[T] += chunk_ms
        print(
            f"  T={T:4d} {name:18s} ({count:3d}x {lbytes/1e6:6.1f}MB): "
            f"med={med_ms:6.2f}ms best={best_ms:6.2f}ms | bus={bus_gbps:5.1f} GB/s | chunk={chunk_ms:7.1f}ms"
        )
    for T, tot in sorted(by_T_ms.items()):
        print(f"  TOTAL CHUNK COLLECTIVES (T={T}, baseline 2048 topk AG): {tot:.1f} ms")
    return 0


def print_maintenance_commands() -> None:
    print(
        """=== Maintenance-Window 1-Chunk Prefill Profiling Commands (Run ONLY when k31-hybrid is stopped!) ===

1) Exact 11-subsystem CUDA-event breakdown on live r10 at T=3456 (and T=4608):
   # Launch r10 with profiler hook mounted read-only (zero image rebuild):
   EXTRA_DOCKER_ARGS="-v /opt/moet/diagnostics/prefill_turbo/profile_prefill_r10.py:/opt/vllm-moet/k31/cpu_tier/profile_prefill_r10.py:ro \\
     -e VLLM_MOET_K31_PREFILL_PROFILE=1 \\
     -e VLLM_MOET_K31_PREFILL_PROFILE_OUT=/tmp/prefill_profile_r10.jsonl" \\
   WAIT_READY=1 /opt/moet/run-k31-hybrid-r10.sh
   # Send one cold 4K/16K prompt and read rank-0 breakdown in `docker logs k31-hybrid | grep prefill-profile`!

2) Standalone 8-GPU NCCL prefill collective sweep (compare SYS vs PHB vs PXB vs Tree vs Ring):
   for p2p in SYS PHB PXB; do
     for algo in "" Ring Tree; do
       docker run --rm --gpus '"device=0,1,2,3,4,5,6,7"' --ipc host \\
         -e NCCL_P2P_DISABLE=0 -e NCCL_P2P_LEVEL=$p2p ${algo:+-e NCCL_ALGO=$algo} \\
         -e NCCL_MIN_NCHANNELS=16 -e NCCL_BUFFSIZE=16777216 \\
         -v /opt/moet/diagnostics/prefill_turbo:/work:ro \\
         --entrypoint python3 vllm-moet-sm120:k31-hybrid-r10 \\
         /work/profile_prefill_r10.py --bench-nccl --tokens 3456,4096,4608
     done
   done
"""
    )


def run_self_test() -> int:
    """CPU-only self-test verifying hook orchestration and JSON report generation (zero GPU/CUDA)."""
    with tempfile.TemporaryDirectory(prefix="prefill_prof_test_") as td:
        out_file = os.path.join(td, "prof.jsonl")
        prof = PrefillTurboProfiler(min_tokens=128, sync_mode=False, out_path=out_file, rank=0)
        prof.begin_step()
        prof.note_tokens(3456)
        with prof.scope("streamed_moe", nbytes=102_900_000_000):
            time.sleep(0.002)
        with prof.scope("nccl_tp_ar_7168", nbytes=49_550_000):
            time.sleep(0.001)
        with prof.scope("dsa_mla_kernel"):
            prof.note_host_sync("trellis.prepare_mqa")
            time.sleep(0.001)
        rep = prof.end_step()
        assert rep is not None
        assert rep["tokens"] == 3456
        assert rep["wall_ms"] >= 3.5
        assert set(rep["subsystems"].keys()) == {"streamed_moe", "nccl_tp_ar_7168", "dsa_mla_kernel"}
        assert rep["host_sync_counts"]["trellis.prepare_mqa"] == 1
        lines = Path(out_file).read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 1
        loaded = json.loads(lines[0])
        assert loaded["tokens"] == 3456
        prof.uninstall()
    print("[PASS] profile_prefill_r10.py --self-test passed (CPU-only, 0 CUDA).")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Maintenance-window prefill profiler for Kimi-K3.1-Pro r10/r11")
    ap.add_argument("--bench-nccl", action="store_true", help="Run 8-GPU NCCL prefill collective benchmark (offline only)")
    ap.add_argument("--tokens", default="3456,4096,4608", help="Comma-separated chunk sizes for --bench-nccl")
    ap.add_argument("--reps", type=int, default=10, help="Measured repetitions per collective shape")
    ap.add_argument("--force", action="store_true", help="Override active k31-hybrid safety check (NOT for live serving)")
    ap.add_argument("--print-cmd", action="store_true", help="Print exact maintenance-window profiling commands")
    ap.add_argument("--self-test", action="store_true", help="Run CPU-only self-test (no CUDA)")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()
    if args.print_cmd:
        print_maintenance_commands()
        return 0
    if args.bench_nccl:
        toks = [int(x) for x in args.tokens.split(",") if x.strip()]
        return run_nccl_bench(toks, args.reps, args.force)
    print_maintenance_commands()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
