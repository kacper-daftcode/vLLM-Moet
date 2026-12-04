"""Rank-0-only Zero-Storage On-The-Fly MoE Latent Activation + Input Hessian Collector
for Kimi-K3.1-Pro Plan M3d / M3a EXL3 MoE Quantization (`vllm-moet-sm120:k31-hybrid-r11`).

Why this design beats saving per-expert down_proj Hessians (500+ GiB -> 6.9 GiB total!):
  - Hooks `KimiMoE._maybe_overlap_router_and_down_proj` on Rank 0 ONLY (Ranks 1..7 untouched),
    capturing the EXACT replicated routed-expert latent input `X_l [T, 3584]` (post-`routed_expert_down_proj`)
    across all 92 MoE layers (`L = 1..92`, matching `/data/packs/k31-hybrid/rank{r}/layer{01..92}.bin`).
    (Fixes the double mismatch in the GPU-0 pilot which used post-expert `L67.routed_expert_up`!)
  - Per MoE layer `L = 1..92`:
      1. `L{L}.moe_latent.pt`: raw `torch.Tensor [N_cal, 3584] bfloat16` (`N_cal = 4096` -> `28.0 MiB/L`,
         **2.52 GiB / 2.70 GB** total across 92 layers!), uniformly sampled across the entire diverse
         calibration stream via deterministic vectorized Algorithm R reservoir sampling.
         During quantization, each expert `e`'s `[384, 384]` `down_proj` Hessian is computed ON-THE-FLY
         on GPU via `Y_e = SiTU(X_l @ W1_e^T, X_l @ W3_e^T)` -> `H_down[l, e] = (Y_e^T Y_e) / N_cal`
         (`4096 / 384 = 10.67x` oversampled full-rank, **0 bytes** of `H_down` stored on disk!).
      2. `L{L}.H_in.pt`: `{"H_mean": float32 [3584, 3584], "count": int, "diag_mean": float, "trace": float}`
         (`49.0 MiB/L`, **4.40 GiB / 4.73 GB** total!), accumulated in `float64` over ALL `~30K-45K`
         calibration tokens (`>8x` oversampled full-rank for `gate_proj` & `up_proj`!).
      3. `L1.moe_latent_test.pt` (for layers in `VLLM_MOET_K31_M3_TEST_LAYERS`, default `"1"`):
         strictly disjoint held-out test reservoir `[N_test, 3584] bfloat16` (`N_test = 512`, `3.5 MiB`),
         carved via `(stream_idx % 32) == 31` BEFORE `H_in` / `X_cal` accumulation so `--verify-1layer`
         measures leak-free held-out SQNR!

Environment variables:
  VLLM_MOET_K31_M3_ACTS_DIR    : output dir (e.g. /moe_acts -> /data/cache/k31-moe-acts-m3)
  VLLM_MOET_K31_M3_N_CAL       : calibration reservoir rows per layer (default: 4096)
  VLLM_MOET_K31_M3_N_TEST      : disjoint held-out test reservoir rows on test layers (default: 512)
  VLLM_MOET_K31_M3_TEST_LAYERS : comma-separated 1-based layer IDs to hold out test rows (default: "1")
  VLLM_MOET_K31_M3_TEST_MOD    : holdout modulo on test layers (default: 32 -> 3.125% held out)
  VLLM_MOET_K31_M3_SEED        : deterministic reservoir RNG seed (default: 20261204)
"""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

MOE_LATENT_DIM = 3584
NUM_MOE_LAYERS = 92

_INSTALLED = False
_RANK: int | None = None
_COLLECTOR: MoEActCollector | None = None


def _get_rank() -> int:
    global _RANK
    if _RANK is None:
        try:
            from vllm.distributed import get_tensor_model_parallel_rank
            _RANK = int(get_tensor_model_parallel_rank())
        except Exception:
            _RANK = 0
    return _RANK


class _LayerReservoir:
    """Fixed-memory deterministic Algorithm R reservoir storing [cap, D] bf16 rows on CPU."""

    def __init__(self, cap: int, dim: int, seed: int) -> None:
        self.cap = int(cap)
        self.dim = int(dim)
        self.rng = np.random.default_rng(int(seed))
        self.buf = torch.empty((self.cap, self.dim), dtype=torch.bfloat16, device="cpu")
        self.seen = 0

    @property
    def filled(self) -> int:
        return min(self.seen, self.cap)

    def add_rows(self, rows_bf16_cpu: torch.Tensor) -> None:
        """Update reservoir with a contiguous [M, D] bfloat16 CPU tensor (exact Algorithm R)."""
        m = int(rows_bf16_cpu.shape[0])
        if m == 0 or self.cap <= 0:
            return
        idx = 0
        if self.seen < self.cap:
            take = min(m, self.cap - self.seen)
            self.buf[self.seen : self.seen + take].copy_(rows_bf16_cpu[:take])
            self.seen += take
            idx = take
        rem = m - idx
        if rem > 0:
            # Exact vectorized Algorithm R: for 1-based stream index n = seen + 1 .. seen + rem,
            # draw j uniformly in [0, n - 1]; if j < cap, replace buf[j].
            ns = np.arange(self.seen + 1, self.seen + rem + 1, dtype=np.int64)
            # rng.integers(0, ns) is exact uniform integer in [0, n_i) for each element i
            js = self.rng.integers(0, ns)
            keep_pos = np.nonzero(js < self.cap)[0]
            if keep_pos.size > 0:
                src_base = rows_bf16_cpu[idx:]
                for pos in keep_pos.tolist():
                    self.buf[int(js[pos])].copy_(src_base[pos])
            self.seen += rem

    def finalize(self) -> torch.Tensor:
        return self.buf[: self.filled].contiguous().clone()


class MoEActCollector:
    """Rank-0 per-layer MoE latent activation + full-rank H_in collector (CPU-unit-testable)."""

    def __init__(
        self,
        out_dir: str | Path,
        n_cal: int = 4096,
        n_test: int = 512,
        test_layers: tuple[int, ...] = (1,),
        test_mod: int = 32,
        seed: int = 20261204,
        latent_dim: int = MOE_LATENT_DIM,
        small_batch_flush: int = 256,
    ) -> None:
        self.out_dir = Path(out_dir)
        self.n_cal = int(n_cal)
        self.n_test = int(n_test)
        self.test_layers = frozenset(int(x) for x in test_layers)
        self.test_mod = max(2, int(test_mod))
        self.seed = int(seed)
        self.latent_dim = int(latent_dim)
        self.small_batch_flush = max(1, int(small_batch_flush))

        self._lock = threading.Lock()
        self._dumped = False
        self._layers: dict[int, dict[str, Any]] = {}

    def _get_layer_state(self, layer_idx: int) -> dict[str, Any]:
        st = self._layers.get(layer_idx)
        if st is None:
            st = {
                "H_sum": torch.zeros((self.latent_dim, self.latent_dim), dtype=torch.float64, device="cpu"),
                "count": 0,
                "raw_seen": 0,
                "dropped_nonfinite": 0,
                "row_buf": [],
                "row_buf_cnt": 0,
                "cal_res": _LayerReservoir(self.n_cal, self.latent_dim, seed=self.seed),
                "test_res": (
                    _LayerReservoir(self.n_test, self.latent_dim, seed=self.seed + 7919)
                    if layer_idx in self.test_layers
                    else None
                ),
            }
            self._layers[layer_idx] = st
        return st

    def _accum_h(self, st: dict[str, Any], x2d: torch.Tensor) -> None:
        """Compute X^T X on x2d's device in fp32 and accumulate into fp64 CPU sum (caller holds _lock)."""
        t_rows = int(x2d.shape[0])
        if t_rows == 0:
            return
        xf = x2d.float()
        gram = (xf.T @ xf).to(device="cpu", dtype=torch.float64)
        st["H_sum"].add_(gram)
        st["count"] += t_rows

    def record(self, layer_idx: int, x: torch.Tensor) -> None:
        """Record routed latent input `x` ([..., 3584]) for 1-based MoE layer `layer_idx` (1..92)."""
        if layer_idx < 1 or layer_idx > NUM_MOE_LAYERS or x.numel() == 0:
            return
        x2d = x.detach().reshape(-1, x.shape[-1])
        if int(x2d.shape[1]) != self.latent_dim or int(x2d.shape[0]) == 0:
            return

        # Filter any non-finite rows cleanly before updating H_in or reservoirs
        finite_mask = torch.isfinite(x2d).all(dim=1)
        n_total_in = int(x2d.shape[0])
        n_finite = int(finite_mask.sum().item())
        n_dropped = n_total_in - n_finite
        if n_finite == 0:
            with self._lock:
                self._get_layer_state(layer_idx)["dropped_nonfinite"] += n_dropped
            return
        if n_dropped > 0:
            x2d = x2d[finite_mask]

        with self._lock:
            st = self._get_layer_state(layer_idx)
            st["dropped_nonfinite"] += n_dropped

            # Optionally carve a strictly disjoint held-out test split on test_layers (default: Layer 1)
            if st["test_res"] is not None:
                raw0 = st["raw_seen"]
                stream_ids = torch.arange(raw0, raw0 + n_finite, device=x2d.device, dtype=torch.int64)
                is_test = (stream_ids % self.test_mod) == (self.test_mod - 1)
                st["raw_seen"] += n_finite
                if bool(is_test.any().item()):
                    x_test_cpu = x2d[is_test].to(device="cpu", dtype=torch.bfloat16).contiguous()
                    st["test_res"].add_rows(x_test_cpu)
                x_train = x2d[~is_test]
            else:
                st["raw_seen"] += n_finite
                x_train = x2d

            t_tr = int(x_train.shape[0])
            if t_tr == 0:
                return

            # 1. Update fixed-size [N_cal, 3584] bf16 calibration reservoir on CPU
            x_train_cpu = x_train.to(device="cpu", dtype=torch.bfloat16).contiguous()
            st["cal_res"].add_rows(x_train_cpu)

            # 2. Update full-rank [3584, 3584] H_in accumulator
            if t_tr >= 64:
                self._accum_h(st, x_train)
            else:
                st["row_buf"].append(x_train_cpu)
                st["row_buf_cnt"] += t_tr
                if st["row_buf_cnt"] >= self.small_batch_flush:
                    cat = torch.cat(st["row_buf"], dim=0).to(device=x_train.device)
                    self._accum_h(st, cat)
                    del cat
                    st["row_buf"].clear()
                    st["row_buf_cnt"] = 0

    def dump(self, compute_device: torch.device | str = "cpu") -> dict[str, Any]:
        """Flush pending buffers and atomically write all layer files + manifest.json + DONE_0."""
        with self._lock:
            if self._dumped:
                return {}
            self._dumped = True
            t0 = time.perf_counter()
            dev = torch.device(compute_device)
            self.out_dir.mkdir(parents=True, exist_ok=True)

            manifest_layers: dict[str, Any] = {}
            tot_x_bytes = 0
            tot_h_bytes = 0
            tot_test_bytes = 0

            for L in sorted(self._layers.keys()):
                st = self._layers[L]
                if st["row_buf_cnt"] > 0 and st["row_buf"]:
                    cat = torch.cat(st["row_buf"], dim=0).to(device=dev)
                    self._accum_h(st, cat)
                    del cat
                    st["row_buf"].clear()
                    st["row_buf_cnt"] = 0

                cnt = int(st["count"])
                if cnt > 0:
                    h_mean = (st["H_sum"] / float(cnt)).to(torch.float32).contiguous()
                else:
                    h_mean = torch.zeros((self.latent_dim, self.latent_dim), dtype=torch.float32)

                # Symmetrize fp32 H_mean numerically against tiny GEMM rounding asymmetry
                h_mean = (0.5 * (h_mean + h_mean.T)).contiguous()
                diag = torch.diagonal(h_mean)
                h_diag_mean = float(diag.mean().item())
                h_trace = float(diag.sum().item())

                x_cal = st["cal_res"].finalize()
                x_f32 = x_cal.float()
                x_rms = float(torch.sqrt(torch.mean(x_f32 * x_f32)).item()) if x_cal.numel() else 0.0
                x_absmax = float(x_f32.abs().max().item()) if x_cal.numel() else 0.0

                # Atomic write L{L}.moe_latent.pt (raw Tensor [N_cal, 3584] bf16 — weights_only=True!)
                x_path = self.out_dir / f"L{L}.moe_latent.pt"
                x_tmp = self.out_dir / f"L{L}.moe_latent.pt.tmp"
                torch.save(x_cal, str(x_tmp))
                os.replace(x_tmp, x_path)
                bx = x_path.stat().st_size
                tot_x_bytes += bx

                # Atomic write L{L}.H_in.pt (dict of Tensor + scalars — weights_only=True!)
                h_path = self.out_dir / f"L{L}.H_in.pt"
                h_tmp = self.out_dir / f"L{L}.H_in.pt.tmp"
                torch.save(
                    {
                        "H_mean": h_mean,
                        "count": cnt,
                        "diag_mean": h_diag_mean,
                        "trace": h_trace,
                        "layer": int(L),
                    },
                    str(h_tmp),
                )
                os.replace(h_tmp, h_path)
                bh = h_path.stat().st_size
                tot_h_bytes += bh

                n_test_saved = 0
                b_test = 0
                if st["test_res"] is not None:
                    x_test = st["test_res"].finalize()
                    n_test_saved = int(x_test.shape[0])
                    t_path = self.out_dir / f"L{L}.moe_latent_test.pt"
                    t_tmp = self.out_dir / f"L{L}.moe_latent_test.pt.tmp"
                    torch.save(x_test, str(t_tmp))
                    os.replace(t_tmp, t_path)
                    b_test = t_path.stat().st_size
                    tot_test_bytes += b_test

                manifest_layers[str(L)] = {
                    "layer": int(L),
                    "n_total_H": cnt,
                    "n_cal_rows": int(x_cal.shape[0]),
                    "n_test_rows": n_test_saved,
                    "dropped_nonfinite": int(st["dropped_nonfinite"]),
                    "latent_dim": self.latent_dim,
                    "H_diag_mean": round(h_diag_mean, 8),
                    "H_trace": round(h_trace, 4),
                    "x_cal_rms": round(x_rms, 6),
                    "x_cal_absmax": round(x_absmax, 6),
                    "x_file": x_path.name,
                    "H_file": h_path.name,
                    "x_bytes": bx,
                    "H_bytes": bh,
                    "test_bytes": b_test,
                }

            manifest = {
                "format": "k31_moe_acts_m3_v1",
                "num_layers_captured": len(manifest_layers),
                "expected_layers": NUM_MOE_LAYERS,
                "latent_dim": self.latent_dim,
                "n_cal_target": self.n_cal,
                "n_test_target": self.n_test,
                "test_layers": sorted(self.test_layers),
                "test_mod": self.test_mod,
                "seed": self.seed,
                "total_x_bytes": tot_x_bytes,
                "total_H_bytes": tot_h_bytes,
                "total_test_bytes": tot_test_bytes,
                "total_bytes": tot_x_bytes + tot_h_bytes + tot_test_bytes,
                "dump_sec": round(time.perf_counter() - t0, 2),
                "layers": manifest_layers,
            }
            m_path = self.out_dir / "manifest.json"
            m_tmp = self.out_dir / "manifest.json.tmp"
            m_tmp.write_text(json.dumps(manifest, indent=2) + "\n")
            os.replace(m_tmp, m_path)

            d_path = self.out_dir / "DONE_0"
            d_tmp = self.out_dir / "DONE_0.tmp"
            d_tmp.write_text(
                f"rank=0 layers={len(manifest_layers)} total_bytes={manifest['total_bytes']}\n"
            )
            os.replace(d_tmp, d_path)
            print(
                f"[k31-m3-acts] rank 0 dumped {len(manifest_layers)} MoE layers "
                f"(X_l={tot_x_bytes/1024**3:.2f} GiB, H_in={tot_h_bytes/1024**3:.2f} GiB) "
                f"in {manifest['dump_sec']:.1f}s -> {self.out_dir}",
                flush=True,
            )
            return manifest


def install() -> None:
    """Install Rank-0 MoE latent activation hook onto `KimiMoE._maybe_overlap_router_and_down_proj`."""
    global _INSTALLED, _COLLECTOR
    out_dir_str = os.environ.get("VLLM_MOET_K31_M3_ACTS_DIR", "").strip()
    if _INSTALLED or not out_dir_str:
        return
    _INSTALLED = True

    n_cal = int(os.environ.get("VLLM_MOET_K31_M3_N_CAL", "4096"))
    n_test = int(os.environ.get("VLLM_MOET_K31_M3_N_TEST", "512"))
    test_layers_raw = os.environ.get("VLLM_MOET_K31_M3_TEST_LAYERS", "1")
    test_layers = tuple(int(x) for x in test_layers_raw.split(",") if x.strip())
    test_mod = int(os.environ.get("VLLM_MOET_K31_M3_TEST_MOD", "32"))
    seed = int(os.environ.get("VLLM_MOET_K31_M3_SEED", "20261204"))

    out_dir = Path(out_dir_str)
    collect_flag = out_dir / "COLLECT_ON"
    dump_flag = out_dir / "DUMP_NOW"
    _COLLECTOR = MoEActCollector(
        out_dir=out_dir,
        n_cal=n_cal,
        n_test=n_test,
        test_layers=test_layers,
        test_mod=test_mod,
        seed=seed,
    )

    from vllm.models.kimi_k3.nvidia.model import KimiMoE

    orig_fn = KimiMoE._maybe_overlap_router_and_down_proj

    def hooked_overlap_router_and_down_proj(self, hidden_states):
        routed_hidden_states, router_output, topk_ids = orig_fn(self, hidden_states)
        if _get_rank() == 0 and _COLLECTOR is not None:
            if collect_flag.is_file():
                layer_idx = int(getattr(self, "layer_idx", -1))
                if 1 <= layer_idx <= NUM_MOE_LAYERS:
                    _COLLECTOR.record(layer_idx, routed_hidden_states)
            elif not _COLLECTOR._dumped and dump_flag.is_file():
                _COLLECTOR.dump(compute_device=routed_hidden_states.device)
        return routed_hidden_states, router_output, topk_ids

    KimiMoE._maybe_overlap_router_and_down_proj = hooked_overlap_router_and_down_proj
    print(
        f"[k31-m3-acts] hook installed on KimiMoE._maybe_overlap_router_and_down_proj "
        f"(dir={out_dir}, N_cal={n_cal}, N_test={n_test}, test_layers={list(test_layers)}, rank0-only)",
        flush=True,
    )
