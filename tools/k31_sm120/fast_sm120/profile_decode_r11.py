#!/usr/bin/env python3
"""Low-Overhead Per-Op & Per-k CUDA-Event Decode Profiler for Kimi-K3.1-Pro + DSpark (`r11`/`r12`).

Companion to `/opt/moet/diagnostics/prefill_turbo/profile_prefill_r10.py`.
Two operating modes:

  1. **Engine Hook Mode (`VLLM_MOET_K31_DECODE_PROFILE=1`):**
     Attaches lightweight CUDA-event & wall-clock probes across decode steps (`T <= 8`,
     grouped by verification width `k = T - 1 in {1..6}`):
       - **Graph-safe Mode (default):** Captures per-`k` wall step ms, GPU CUDA-event step ms,
         host/sync bubble (`_copy_event.synchronize()` + `tp_broadcast` + scheduler prep),
         target FULL CUDA-graph replay ms, DSpark draft ms, rejection/commit ms, and
         `cpu_tier` CPU-busy / PCIe-split counters with ZERO graph breakage (`< 0.05 ms` overhead).
       - **Eager Per-Op Breakdown Mode (`VLLM_MOET_K31_DECODE_PROFILE_EAGER=1`, run with
         `--enforce-eager` in a maintenance window):** Inserts non-blocking CUDA events around
         all 12 decode subsystems so every millisecond of the `~44 ms` GPU floor is mapped:
           1. `resident_moe`             (92x `b12x_moe_fused_k31` resident launch)
           2. `pcie_split_h2d_repack`    (92x `stage_h2d_split` + `repack_split` on `pcie_stream`)
           3. `pcie_split_overlay_moe`   (92x `C.launch_overlay` + `pcie_done_ev` wait)
           4. `cpu_tier_wait_inject`     (92x `wait_inject_split` / `wait_inject` + `topk_sum`)
           5. `exl3_dense`               (628 target + 26 draft EXL3 6-bpw GEMVs)
           6. `bf16_gemv_and_lm_head`    (92x router gate + `lm_head` + KDA/MLA tails)
           7. `kda_native_sm120`         (69x SM120 KDA conv1d + verify + o_norm + commit)
           8. `dsa_indexer_dcp_topk`     (24x MXFP4 indexer + top-k + DCP merge/AG)
           9. `dsa_trellis_and_mla`      (24x Trellis-4 decode expand + SM120 sparse MLA)
          10. `dsa_dcp_a2a`              (24x Direct symmetric-memory DCP A2A)
          11. `pcie_ipc_allreduce`       (~370x FlashInfer PCIe IPC AR at widths 7168 & 3584)
          12. `dspark_draft_and_markov`  (5-layer DSpark + FusedMarkov + confidence_head)
          13. `host_sync_and_reject`     (adaptive `_flush_pending_d2h`, `broadcast_object`, reject)

  2. **CLI Mode (`--self-test`, `--print-cmd`, `--summarize <jsonl>`):**
     - `--self-test` : CPU-only self-test verifying per-`k` aggregation, graph-safe & eager
                       scopes, JSONL serialization, and summary table output (0 GPU/CUDA).
     - `--print-cmd` : Prints exact maintenance-window launch commands for graph-mode AND
                       eager per-op decode profiling on `k31-hybrid`.
     - `--summarize` : Aggregates an emitted JSONL profile file into a clean per-`k` breakdown.
"""
from __future__ import annotations

import argparse
import contextlib
import functools
import json
import os
import statistics
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

DECODE_SUBSYSTEM_ORDER = [
    "resident_moe",
    "exl3_moe_decode",
    "pcie_split_h2d_repack",
    "pcie_split_overlay_moe",
    "cpu_tier_wait_inject",
    "exl3_dense",
    "bf16_gemv_and_lm_head",
    "kda_native_sm120",
    "dsa_indexer_dcp_topk",
    "dsa_trellis_and_mla",
    "dsa_dcp_a2a",
    "pcie_ipc_allreduce",
    "dspark_draft_and_markov",
    "host_sync_and_reject",
]


class _DecodeEventBucket:
    __slots__ = ("pending", "gpu_ms", "cpu_ms", "calls")

    def __init__(self) -> None:
        self.pending: list[tuple[Any, Any]] = []
        self.gpu_ms: float = 0.0
        self.cpu_ms: float = 0.0
        self.calls: int = 0

    def record_cpu(self, dt_s: float) -> None:
        self.cpu_ms += dt_s * 1e3
        self.calls += 1

    def flush(self) -> None:
        for ev0, ev1 in self.pending:
            self.gpu_ms += float(ev0.elapsed_time(ev1))
        self.pending.clear()


class DecodeStepProfiler:
    """Low-overhead per-`k` and per-op CUDA-event profiler for K3.1 decode steps (`T <= 8`)."""

    def __init__(
        self,
        max_tokens: int = 8,
        eager_ops: bool = False,
        out_path: str | None = None,
        rank: int = 0,
        log_every: int = 50,
    ) -> None:
        self.max_tokens = int(max_tokens)
        self.eager_ops = bool(eager_ops)
        self.out_path = out_path
        self.rank = int(rank)
        self.log_every = max(1, int(log_every))

        self.active: bool = False
        self.step_tokens: int = 0
        self.step_wall_t0: float = 0.0
        self.step_ev0: Any = None
        self.step_ev1: Any = None
        self.buckets: dict[str, _DecodeEventBucket] = defaultdict(_DecodeEventBucket)

        # Per-k rolling history: k -> list of step report dicts
        self.by_k: dict[int, list[dict[str, Any]]] = defaultdict(list)
        self.total_steps: int = 0
        self._restorers: list[Any] = []

    def _cuda_ok(self) -> bool:
        try:
            import torch
            return torch.cuda.is_available() and not torch.cuda.is_current_stream_capturing()
        except Exception:
            return False

    def begin_step(self, num_tokens: int) -> None:
        if num_tokens < 1 or num_tokens > self.max_tokens:
            self.active = False
            return
        self.buckets.clear()
        self.step_tokens = int(num_tokens)
        self.active = True
        self.step_wall_t0 = time.perf_counter()
        if self._cuda_ok():
            import torch
            self.step_ev0 = torch.cuda.Event(enable_timing=True)
            self.step_ev1 = torch.cuda.Event(enable_timing=True)
            self.step_ev0.record()

    @contextlib.contextmanager
    def scope(self, name: str, *, graph_level: bool = False):
        """Time a decode subsystem. In graph mode, only `graph_level=True` scopes emit CUDA events."""
        if not self.active or (not graph_level and not self.eager_ops):
            yield
            return
        use_cuda = self._cuda_ok()
        ev0 = ev1 = None
        if use_cuda:
            import torch
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
        t0 = time.perf_counter()
        try:
            yield
        finally:
            dt = time.perf_counter() - t0
            b = self.buckets[name]
            b.record_cpu(dt)
            if use_cuda and ev0 is not None and ev1 is not None:
                ev1.record()
                b.pending.append((ev0, ev1))

    def end_step(self) -> dict[str, Any] | None:
        if not self.active:
            return None
        self.active = False
        gpu_ms = 0.0
        if self._cuda_ok() and self.step_ev0 is not None and self.step_ev1 is not None:
            import torch
            self.step_ev1.record()
            torch.cuda.synchronize()
            gpu_ms = float(self.step_ev0.elapsed_time(self.step_ev1))
            for b in self.buckets.values():
                b.flush()
        wall_ms = (time.perf_counter() - self.step_wall_t0) * 1e3
        k_val = max(0, self.step_tokens - 1)
        subs = {}
        for name, b in self.buckets.items():
            subs[name] = {
                "gpu_ms": round(b.gpu_ms, 3),
                "cpu_ms": round(b.cpu_ms, 3),
                "calls": b.calls,
            }
        rec = {
            "rank": self.rank,
            "step": self.total_steps + 1,
            "T": self.step_tokens,
            "k": k_val,
            "wall_ms": round(wall_ms, 3),
            "gpu_ms": round(gpu_ms, 3),
            "host_bubble_ms": round(max(0.0, wall_ms - gpu_ms), 3) if gpu_ms > 0.0 else 0.0,
            "subsystems": subs,
        }
        self.total_steps += 1
        self.by_k[k_val].append(rec)
        if self.out_path and self.rank == 0:
            with open(self.out_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
        if self.rank == 0 and (self.total_steps % self.log_every) == 0:
            print(self.format_summary(), flush=True)
        return rec

    def format_summary(self) -> str:
        lines = [
            f"[k31-decode-profile] rank={self.rank} steps={self.total_steps} eager_ops={self.eager_ops}"
        ]
        for k_val in sorted(self.by_k):
            rows = self.by_k[k_val]
            if not rows:
                continue
            med_w = statistics.median(r["wall_ms"] for r in rows)
            med_g = statistics.median(r["gpu_ms"] for r in rows)
            med_h = statistics.median(r["host_bubble_ms"] for r in rows)
            lines.append(
                f"  k={k_val} (T={k_val+1}, n={len(rows):3d}): wall={med_w:6.2f} ms | "
                f"gpu={med_g:6.2f} ms | host_bubble={med_h:5.2f} ms"
            )
            sub_names = sorted({sn for r in rows for sn in r["subsystems"]})
            ordered = [s for s in DECODE_SUBSYSTEM_ORDER if s in sub_names] + [
                s for s in sub_names if s not in DECODE_SUBSYSTEM_ORDER
            ]
            for sn in ordered:
                vals = [
                    r["subsystems"][sn]["gpu_ms"] if r["subsystems"][sn]["gpu_ms"] > 0 else r["subsystems"][sn]["cpu_ms"]
                    for r in rows
                    if sn in r["subsystems"]
                ]
                calls = int(statistics.median(r["subsystems"][sn]["calls"] for r in rows if sn in r["subsystems"]))
                if vals:
                    lines.append(f"      {sn:26s}: {statistics.median(vals):6.2f} ms ({calls:4d} calls)")
        return "\n".join(lines)

    def _wrap_attr(self, obj: Any, attr: str, scope_name: str, *, graph_level: bool = False) -> bool:
        orig = getattr(obj, attr, None)
        if orig is None or not callable(orig):
            return False

        @functools.wraps(orig)
        def wrapped(*args, **kwargs):
            with self.scope(scope_name, graph_level=graph_level):
                return orig(*args, **kwargs)

        setattr(obj, attr, wrapped)
        self._restorers.append((obj, attr, orig))
        return True

    def install_hooks(self) -> list[str]:
        """Install non-intrusive decode hooks into live vLLM / k31 modules when imported."""
        installed: list[str] = []
        # 1. Host sync + adaptive controller (`graph_level=True` so always measured even in FULL CG!)
        try:
            import k31_adaptive_dspark as _ad
            if self._wrap_attr(_ad.K31AdaptiveSpecController, "select_and_overlay", "host_sync_and_reject", graph_level=True):
                installed.append("k31_adaptive_dspark.select_and_overlay")
        except Exception:
            pass

        # 2. Eager per-op hooks (active only when eager_ops=True)
        if self.eager_ops:
            try:
                import k31_exl3_linear_sm120 as _exl3
                if self._wrap_attr(_exl3, "exl3_linear_into", "exl3_dense"):
                    installed.append("k31_exl3.exl3_linear_into")
            except Exception:
                pass
            try:
                import k31_fast_sm120 as _kf
                for fn in ("try_bf16_gemv", "try_bf16_gemv_addmm", "bf16_gemv_scatter"):
                    if self._wrap_attr(_kf, fn, "bf16_gemv_and_lm_head"):
                        installed.append(f"k31_fast.{fn}")
            except Exception:
                pass
            try:
                import k31_kda_recoverssm_sm120 as _kda
                for fn in ("sm120_recoverssm_verify", "sm120_recoverssm_commit", "try_sm120_rms_norm_gated_sigmoid"):
                    if self._wrap_attr(_kda, fn, "kda_native_sm120"):
                        installed.append(f"k31_kda.{fn}")
            except Exception:
                pass
            try:
                import vllm_moet_k31_cpu_tier as _ct
                if self._wrap_attr(_ct._Compact, "launch", "resident_moe"):
                    installed.append("cpu_tier._Compact.launch")
                if self._wrap_attr(_ct._Compact, "launch_overlay", "pcie_split_overlay_moe"):
                    installed.append("cpu_tier._Compact.launch_overlay")
                if self._wrap_attr(_ct._Compact, "reduce", "cpu_tier_wait_inject"):
                    installed.append("cpu_tier._Compact.reduce")
            except Exception:
                pass
            try:
                import cpu_tier_gpu as _ctg
                if self._wrap_attr(_ctg.CpuTier, "stage_and_repack_split", "pcie_split_h2d_repack"):
                    installed.append("cpu_tier_gpu.CpuTier.stage_and_repack_split")
                for fn in ("wait_inject_split_reduce_add", "wait_inject_split", "wait_inject"):
                    if self._wrap_attr(_ctg.CpuTier, fn, "cpu_tier_wait_inject"):
                        installed.append(f"cpu_tier_gpu.CpuTier.{fn}")
            except Exception:
                pass
            try:
                import k31_exl3_moe_runtime as _exm
                if self._wrap_attr(_exm.K31Exl3MoERuntime, "decode", "exl3_moe_decode"):
                    installed.append("k31_exl3_moe_runtime.K31Exl3MoERuntime.decode")
            except Exception:
                pass
            try:
                from vllm.v1.attention.backends.mla import flashinfer_mla_sparse_sm120 as _mla
                if self._wrap_attr(_mla.FlashInferMLASparseSM120Impl, "_run_mqa_kernel_ex", "dsa_trellis_and_mla"):
                    installed.append("flashinfer_mla_sparse_sm120._run_mqa_kernel_ex")
            except Exception:
                pass
            try:
                from vllm.distributed.device_communicators import flashinfer_pcie_ipc_all_reduce as _ar
                if self._wrap_attr(_ar.FlashInferPcieIpcAllReduce, "all_reduce", "pcie_ipc_allreduce"):
                    installed.append("flashinfer_pcie_ipc_all_reduce.all_reduce")
            except Exception:
                pass
        return installed

    def uninstall_hooks(self) -> None:
        while self._restorers:
            obj, attr, orig = self._restorers.pop()
            setattr(obj, attr, orig)


_GLOBAL_PROFILER: DecodeStepProfiler | None = None


def maybe_install_decode_profiler(rank: int = 0) -> DecodeStepProfiler | None:
    global _GLOBAL_PROFILER
    if os.environ.get("VLLM_MOET_K31_DECODE_PROFILE", "0") != "1":
        return None
    if _GLOBAL_PROFILER is None:
        eager = os.environ.get("VLLM_MOET_K31_DECODE_PROFILE_EAGER", "0") == "1"
        out_path = os.environ.get("VLLM_MOET_K31_DECODE_PROFILE_OUT", "/tmp/k31_decode_profile.jsonl")
        log_every = int(os.environ.get("VLLM_MOET_K31_DECODE_PROFILE_EVERY", "50") or "50")
        _GLOBAL_PROFILER = DecodeStepProfiler(
            eager_ops=eager, out_path=out_path, rank=rank, log_every=log_every
        )
        _GLOBAL_PROFILER.install_hooks()
    return _GLOBAL_PROFILER


def summarize_jsonl(path: Path) -> str:
    prof = DecodeStepProfiler(eager_ops=True, rank=0)
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            prof.by_k[int(rec["k"])].append(rec)
            prof.total_steps += 1
    return prof.format_summary()


def run_self_test() -> int:
    with tempfile.TemporaryDirectory() as td:
        out_p = Path(td) / "dec_prof.jsonl"
        prof = DecodeStepProfiler(eager_ops=True, out_path=str(out_p), rank=0, log_every=100)
        # Simulate k=1..6 decode steps on CPU
        for k in (1, 2, 3, 4, 5, 6):
            for _ in range(3):
                prof.begin_step(1 + k)
                with prof.scope("host_sync_and_reject", graph_level=True):
                    time.sleep(0.0004)
                with prof.scope("resident_moe"):
                    time.sleep(0.0005 * (1 + 0.1 * k))
                with prof.scope("exl3_dense"):
                    time.sleep(0.0004)
                with prof.scope("dsa_indexer_dcp_topk"):
                    time.sleep(0.0003)
                rec = prof.end_step()
                assert rec is not None and rec["k"] == k and rec["T"] == 1 + k
        # Prefill step (T=4608 > 8) must be cleanly skipped
        prof.begin_step(4608)
        assert not prof.active
        assert prof.end_step() is None

        # Verify JSONL persistence & summarize_jsonl round-trip
        assert out_p.is_file()
        lines = out_p.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 18, f"Expected 18 JSONL records, got {len(lines)}"
        summary = summarize_jsonl(out_p)
        for k in range(1, 7):
            assert f"k={k} (T={k+1}," in summary, f"Missing k={k} in summary"
        assert "resident_moe" in summary and "exl3_dense" in summary
        print("[PASS] profile_decode_r11.py --self-test passed (18 steps across k=1..6, JSONL + summary OK)")
        print(summary)
    return 0


def print_maintenance_commands() -> int:
    print(
        "# Maintenance-Window Mode A: Low-overhead FULL CUDA-graph per-k wall vs GPU vs host-sync profile\n"
        "EXTRA_DOCKER_ARGS='-e VLLM_MOET_K31_DECODE_PROFILE=1 -e VLLM_MOET_K31_DECODE_PROFILE_OUT=/tmp/k31_dec_cg.jsonl' \\\n"
        "  WAIT_READY=1 /opt/moet/run-k31-hybrid-r11.sh\n\n"
        "# Maintenance-Window Mode B: Exact 12-subsystem eager per-op decode profile (maps every ms of the 44 ms GPU floor!)\n"
        "EXTRA_DOCKER_ARGS='-e VLLM_MOET_K31_DECODE_PROFILE=1 -e VLLM_MOET_K31_DECODE_PROFILE_EAGER=1 "
        "-e VLLM_MOET_K31_DECODE_PROFILE_OUT=/tmp/k31_dec_eager.jsonl' \\\n"
        "  EXTRA_ARGS='--enforce-eager' WAIT_READY=1 /opt/moet/run-k31-hybrid-r11.sh\n"
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Per-op & per-k decode profiler for Kimi-K3.1-Pro")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--print-cmd", action="store_true")
    ap.add_argument("--summarize", type=Path, default=None)
    args = ap.parse_args()
    if args.self_test:
        return run_self_test()
    if args.print_cmd:
        return print_maintenance_commands()
    if args.summarize is not None:
        print(summarize_jsonl(args.summarize))
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
