#!/usr/bin/env python3
"""8-GPU parallel EXL3 K=6 L=16 mul1 Hessian-calibrated quantizer for Kimi-K3.1-Pro + DSpark.

Reads original BF16 safetensors from /model (/data/models/Kimi-K3.1-Pro) and /draft
(/data/models/Kimi-K3.1-Pro-DSpark-preview) + real X^T X Hessians from /hessians (/tmp/k31_hessians),
quantizes all large Linear layers per TP=8 shard (and replicated layers once), and saves:
  /out/replicated.safetensors
  /out/rank{0..7}.safetensors
  /out/manifest.json

Each EXL3 entry `<key>` stores:
  <key>.trellis : int16 [M_pad//16, K//16, 96]  (M-major tiles for contiguous K-walk on SM120!)
  <key>.suh     : float16 [K]
  <key>.svh     : float16 [M_pad]
and manifest.json records orig_m, pad_m, k, proxy_err, rel_rms, hessian_count, hybrid_tail_rows.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
import types
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def setup_exllamav3_quant(ext_dir: str, repo_dir: str):
    sys.path.insert(0, ext_dir)
    import exllamav3_ext

    def make_pkg(name, path):
        m = types.ModuleType(name)
        m.__path__ = [path]
        sys.modules[name] = m
        return m

    make_pkg("exllamav3", f"{repo_dir}/exllamav3")
    make_pkg("exllamav3.modules", f"{repo_dir}/exllamav3/modules")
    make_pkg("exllamav3.modules.quant", f"{repo_dir}/exllamav3/modules/quant")
    make_pkg("exllamav3.modules.quant.exl3_lib", f"{repo_dir}/exllamav3/modules/quant/exl3_lib")
    make_pkg("exllamav3.util", f"{repo_dir}/exllamav3/util")
    ext_mod = types.ModuleType("exllamav3.ext")
    ext_mod.exllamav3_ext = exllamav3_ext
    sys.modules["exllamav3.ext"] = ext_mod

    import exllamav3.util.hadamard  # noqa: F401
    import exllamav3.util.memory  # noqa: F401
    import exllamav3.util.progress  # noqa: F401
    import exllamav3.util.tensor  # noqa: F401
    sys.modules["exllamav3.util"].cuda_sync_active = lambda: torch.cuda.synchronize()
    from exllamav3.modules.quant.exl3_lib.quantize import quantize_exl3
    return quantize_exl3


class CheckpointReader:
    def __init__(self, model_dir: Path):
        self.model_dir = model_dir
        idx_path = model_dir / "model.safetensors.index.json"
        if idx_path.is_file():
            self.weight_map = json.loads(idx_path.read_text())["weight_map"]
        else:
            single = model_dir / "model.safetensors"
            with safe_open(str(single), framework="pt", device="cpu") as f:
                self.weight_map = {k: "model.safetensors" for k in f.keys()}
        self._handles: dict[str, object] = {}

    def get_tensor(self, name: str) -> torch.Tensor:
        fn = self.weight_map[name]
        h = self._handles.get(fn)
        if h is None:
            h = safe_open(str(self.model_dir / fn), framework="pt", device="cpu")
            self._handles[fn] = h
        return h.get_tensor(name)

    def get_slice_rows(self, name: str, r0: int, r1: int) -> torch.Tensor:
        fn = self.weight_map[name]
        h = self._handles.get(fn)
        if h is None:
            h = safe_open(str(self.model_dir / fn), framework="pt", device="cpu")
            self._handles[fn] = h
        return h.get_slice(name)[r0:r1, :].contiguous()

    def get_slice_cols(self, name: str, c0: int, c1: int) -> torch.Tensor:
        fn = self.weight_map[name]
        h = self._handles.get(fn)
        if h is None:
            h = safe_open(str(self.model_dir / fn), framework="pt", device="cpu")
            self._handles[fn] = h
        return h.get_slice(name)[:, c0:c1].contiguous()


def load_hessian(hess_dir: Path, key: str, dev: torch.device) -> tuple[dict, int]:
    """Load H_mean + count from /hessians/rank{r}/{key}.pt into exllamav3 H_data dict."""
    if key.startswith("r") and "." in key and key[1].isdigit():
        r = int(key[1])
        p = hess_dir / f"rank{r}" / f"{key}.pt"
    else:
        p = hess_dir / "rank0" / f"{key}.pt"
    if not p.is_file():
        raise FileNotFoundError(f"Missing Hessian file: {p}")
    d = torch.load(str(p), map_location="cpu", weights_only=True)
    h_mean = d["H_mean"].to(device=dev, dtype=torch.float32)
    cnt = int(d["count"])
    # finalize_capture_H divides H /= count. Pass H_mean with count=1 (if real count > 0) for exact FP64-averaged H!
    h_data = {
        "H": h_mean,
        "count": 1 if cnt > 0 else 0,
        "num_total": cnt,
        "finalized": False,
        "device": dev,
        "first_key": key,
    }
    return h_data, cnt


def quant_one(
    quantize_exl3,
    w_mk: torch.Tensor,
    h_data: dict,
    gpu_idx: int,
    seed: int,
    orig_m: int | None = None,
) -> tuple[dict[str, torch.Tensor], dict]:
    """Quantize W [M, K] (PyTorch Linear weight layout) -> EXL3 K=6 mul1 M-major tiles."""
    m_orig, k = int(w_mk.shape[0]), int(w_mk.shape[1])
    if orig_m is None:
        orig_m = m_orig
    # Pad M up to multiple of 128 if needed (e.g. routed_expert_down_proj 448 -> 512)
    pad_m = ((m_orig + 127) // 128) * 128
    assert k % 128 == 0, f"K={k} not multiple of 128"
    if pad_m != m_orig:
        w_pad = torch.zeros((pad_m, k), dtype=torch.float32)
        w_pad[:m_orig, :] = w_mk.float()
    else:
        w_pad = w_mk.float()
    # exllamav3 quantize_exl3 expects weight in shape (in_features=K, out_features=M)
    w_km = w_pad.T.contiguous()
    w_norm_ref = w_pad[:orig_m].norm().item()

    qargs = {
        "K": 6,
        "mul1": True,
        "devices": [gpu_idx],
        "seed": seed,
        "sigma_reg": 0.025,
        "apply_out_scales": None,
    }
    w_q_km, proxy_err, tensors = quantize_exl3(
        w_km, h_data, qargs, return_weight_q=True, verbose=False
    )
    # Measure unweighted rel RMS on live rows [:orig_m]
    diff_norm = (w_q_km.cpu().T[:orig_m] - w_pad[:orig_m]).norm().item()
    rel_rms = diff_norm / max(w_norm_ref, 1e-12)
    # Transpose trellis from [K//16, M//16, 96] -> [M//16, K//16, 96] int16 for contiguous K-walk!
    tr_mk = tensors["trellis"].permute(1, 0, 2).contiguous().to(dtype=torch.int16, device="cpu")
    suh = tensors["suh"].contiguous().to(dtype=torch.float16, device="cpu")
    svh = tensors["svh"].contiguous().to(dtype=torch.float16, device="cpu")
    del w_q_km, tensors
    info = {
        "orig_m": int(orig_m),
        "pad_m": int(pad_m),
        "k": int(k),
        "proxy_err": float(proxy_err) if proxy_err is not None else -1.0,
        "rel_rms": float(rel_rms),
        "hess_count": int(h_data.get("num_total", 0)),
    }
    return {"trellis": tr_mk, "suh": suh, "svh": svh}, info


def build_jobs_for_rank(rank: int, target_cfg: dict, draft_cfg: dict) -> list[dict]:
    """Return ordered list of quantization jobs for TP rank `rank` (grouped by shared Hessian!)."""
    kda_layers = set(target_cfg["linear_attn_config"]["kda_layers"])
    # Config layer ids are 1-based! vLLM layer indices are 0-based (0..92).
    dsa_layers = {x - 1 for x in target_cfg["linear_attn_config"]["full_attn_layers"]}
    kda_0 = {x - 1 for x in kda_layers}
    num_layers = int(target_cfg["num_hidden_layers"])  # 93
    num_draft = int(draft_cfg["num_hidden_layers"])    # 5

    jobs: list[dict] = []

    # ---- Target layers 0..92 ----
    for L in range(num_layers):
        p = f"language_model.model.layers.{L}"
        if L in kda_0:
            # 1. KDA in_proj_qkvgfab top 6144 rows [q_r(1536), k_r(1536), v_r(1536), g_r(1536)]
            jobs.append({
                "key": f"{p}.self_attn.in_proj_qkvgfab",
                "hess": f"L{L}.attn_in",
                "src": "target_kda_qkvg",
                "layer": L,
                "hybrid_rows": 6144,
            })
            # 2. KDA o_proj [7168, 1536]
            jobs.append({
                "key": f"{p}.self_attn.o_proj",
                "hess": f"r{rank}.L{L}.o_in",
                "src": "target_row",
                "ckpt": f"{p}.self_attn.o_proj.weight",
                "cols": (rank * 1536, (rank + 1) * 1536),
            })
        else:
            assert L in dsa_layers
            # 1. DSA g_proj [1536, 7168]
            jobs.append({
                "key": f"{p}.self_attn.g_proj",
                "hess": f"L{L}.attn_in",
                "src": "target_col",
                "ckpt": f"{p}.self_attn.g_proj.weight",
                "rows": (rank * 1536, (rank + 1) * 1536),
            })
            # 2. DSA q_b_proj [2304, 1536]
            jobs.append({
                "key": f"{p}.self_attn.q_b_proj",
                "hess": f"L{L}.q_a_norm_in",
                "src": "target_col",
                "ckpt": f"{p}.self_attn.q_b_proj.weight",
                "rows": (rank * 2304, (rank + 1) * 2304),
            })
            # 3. DSA o_proj [7168, 1536]
            jobs.append({
                "key": f"{p}.self_attn.o_proj",
                "hess": f"r{rank}.L{L}.o_in",
                "src": "target_row",
                "ckpt": f"{p}.self_attn.o_proj.weight",
                "cols": (rank * 1536, (rank + 1) * 1536),
            })

        if L == 0:
            # Dense L0 MLP
            jobs.append({
                "key": f"{p}.mlp.gate_up_proj",
                "hess": "L0.mlp_in",
                "src": "target_gate_up",
                "ckpt_g": f"{p}.mlp.gate_proj.weight",
                "ckpt_u": f"{p}.mlp.up_proj.weight",
                "rows": (rank * 4224, (rank + 1) * 4224),
            })
            jobs.append({
                "key": f"{p}.mlp.down_proj",
                "hess": f"r{rank}.L0.mlp_down_in",
                "src": "target_row",
                "ckpt": f"{p}.mlp.down_proj.weight",
                "cols": (rank * 4224, (rank + 1) * 4224),
            })
        else:
            # Shared experts gate_up + routed_expert_down_proj share L{L}.moe_in!
            jobs.append({
                "key": f"{p}.block_sparse_moe.shared_experts.gate_up_proj",
                "hess": f"L{L}.moe_in",
                "src": "target_gate_up",
                "ckpt_g": f"{p}.block_sparse_moe.shared_experts.gate_proj.weight",
                "ckpt_u": f"{p}.block_sparse_moe.shared_experts.up_proj.weight",
                "rows": (rank * 768, (rank + 1) * 768),
            })
            jobs.append({
                "key": f"{p}.block_sparse_moe.routed_expert_down_proj",
                "hess": f"L{L}.moe_in",
                "src": "target_col",
                "ckpt": f"{p}.block_sparse_moe.routed_expert_down_proj.weight",
                "rows": (rank * 448, (rank + 1) * 448),
                "orig_m": 448,
            })
            jobs.append({
                "key": f"{p}.block_sparse_moe.shared_experts.down_proj",
                "hess": f"r{rank}.L{L}.shared_down_in",
                "src": "target_row",
                "ckpt": f"{p}.block_sparse_moe.shared_experts.down_proj.weight",
                "cols": (rank * 768, (rank + 1) * 768),
            })
            jobs.append({
                "key": f"{p}.block_sparse_moe.routed_expert_up_proj",
                "hess": f"L{L}.routed_up_in",
                "src": "target_col",
                "ckpt": f"{p}.block_sparse_moe.routed_expert_up_proj.weight",
                "rows": (rank * 896, (rank + 1) * 896),
            })

    # ---- Draft layers 0..4 (vLLM prefixes model.layers.93..97) ----
    for d in range(num_draft):
        vp = f"model.layers.{93 + d}"
        cp = f"layers.{d}"
        jobs.append({
            "key": f"{vp}.self_attn.q_b_proj",
            "hess": f"draft.L{d}.q_a_norm_in",
            "src": "draft_col",
            "ckpt": f"{cp}.self_attn.q_b_proj.weight",
            "rows": (rank * 2304, (rank + 1) * 2304),
        })
        jobs.append({
            "key": f"{vp}.self_attn.o_proj",
            "hess": f"r{rank}.draft.L{d}.o_in",
            "src": "draft_row",
            "ckpt": f"{cp}.self_attn.o_proj.weight",
            "cols": (rank * 1536, (rank + 1) * 1536),
        })
        jobs.append({
            "key": f"{vp}.mlp.gate_up_proj",
            "hess": f"draft.L{d}.mlp_in",
            "src": "draft_gate_up",
            "ckpt_g": f"{cp}.mlp.gate_proj.weight",
            "ckpt_u": f"{cp}.mlp.up_proj.weight",
            "rows": (rank * 1792, (rank + 1) * 1792),
        })
        jobs.append({
            "key": f"{vp}.mlp.down_proj",
            "hess": f"r{rank}.draft.L{d}.mlp_down_in",
            "src": "draft_row",
            "ckpt": f"{cp}.mlp.down_proj.weight",
            "cols": (rank * 1792, (rank + 1) * 1792),
        })
    return jobs


def build_replicated_jobs(target_cfg: dict, draft_cfg: dict) -> list[dict]:
    dsa_layers = sorted(x - 1 for x in target_cfg["linear_attn_config"]["full_attn_layers"])
    num_draft = int(draft_cfg["num_hidden_layers"])
    jobs: list[dict] = []
    # Draft context_proj [7168, 35840] (biggest replicated weight -> put first!)
    jobs.append({
        "key": "model.context_proj",
        "hess": "draft.ctx_in",
        "src": "draft_full",
        "ckpt": "context_proj.weight",
    })
    for L in dsa_layers:
        p = f"language_model.model.layers.{L}"
        jobs.append({
            "key": f"{p}.self_attn.fused_qkv_a_proj",
            "hess": f"L{L}.attn_in",
            "src": "target_full",
            "ckpt": f"{p}.self_attn.q_a_proj.weight",
            "hybrid_rows": 1536,
        })
        jobs.append({
            "key": f"{p}.self_attn.dsa_indexer.wq_index",
            "hess": f"L{L}.q_a_norm_in",
            "src": "target_full",
            "ckpt": f"{p}.self_attn.indexer.wq_b.weight",
        })
    for d in range(num_draft):
        vp = f"model.layers.{93 + d}"
        cp = f"layers.{d}"
        jobs.append({
            "key": f"{vp}.self_attn.fused_qkv_a_proj",
            "hess": f"draft.L{d}.attn_in",
            "src": "draft_full",
            "ckpt": f"{cp}.self_attn.q_a_proj.weight",
            "hybrid_rows": 1536,
            "expect_out_f": 2112,
        })
    return jobs


def load_weight_for_job(job: dict, rank: int, target_r: CheckpointReader, draft_r: CheckpointReader) -> torch.Tensor:
    src = job["src"]
    if src == "target_kda_qkvg":
        L = job["layer"]
        p = f"language_model.model.layers.{L}.self_attn"
        r0, r1 = rank * 1536, (rank + 1) * 1536
        parts = [target_r.get_slice_rows(f"{p}.{n}_proj.weight", r0, r1) for n in ("q", "k", "v", "g")]
        return torch.cat(parts, dim=0)
    if src == "target_col":
        r0, r1 = job["rows"]
        return target_r.get_slice_rows(job["ckpt"], r0, r1)
    if src == "target_row":
        c0, c1 = job["cols"]
        return target_r.get_slice_cols(job["ckpt"], c0, c1)
    if src == "target_gate_up":
        r0, r1 = job["rows"]
        g = target_r.get_slice_rows(job["ckpt_g"], r0, r1)
        u = target_r.get_slice_rows(job["ckpt_u"], r0, r1)
        return torch.cat([g, u], dim=0)
    if src == "target_full":
        return target_r.get_tensor(job["ckpt"])
    if src == "draft_col":
        r0, r1 = job["rows"]
        return draft_r.get_slice_rows(job["ckpt"], r0, r1)
    if src == "draft_row":
        c0, c1 = job["cols"]
        return draft_r.get_slice_cols(job["ckpt"], c0, c1)
    if src == "draft_gate_up":
        r0, r1 = job["rows"]
        g = draft_r.get_slice_rows(job["ckpt_g"], r0, r1)
        u = draft_r.get_slice_rows(job["ckpt_u"], r0, r1)
        return torch.cat([g, u], dim=0)
    if src == "draft_full":
        return draft_r.get_tensor(job["ckpt"])
    raise ValueError(f"Unknown job src {src}")


def run_worker(args) -> int:
    quantize_exl3 = setup_exllamav3_quant(args.exl3_ext_dir, args.exl3_repo_dir)
    gpu_idx = 0  # Each worker runs with CUDA_VISIBLE_DEVICES=<rank>
    dev = torch.device(f"cuda:{gpu_idx}")
    torch.cuda.set_device(dev)

    model_dir = Path(args.model_dir)
    draft_dir = Path(args.draft_dir)
    hess_dir = Path(args.hess_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    target_cfg = json.loads((model_dir / "config.json").read_text())["text_config"]
    draft_cfg = json.loads((draft_dir / "config.json").read_text())
    target_r = CheckpointReader(model_dir)
    draft_r = CheckpointReader(draft_dir)

    if args.mode == "replicated":
        jobs = build_replicated_jobs(target_cfg, draft_cfg)
        out_st = out_dir / "replicated.safetensors"
        out_meta = out_dir / "replicated_meta.json"
        tag = "replicated"
        rank_for_slice = 0
    else:
        rank = int(args.rank)
        jobs = build_jobs_for_rank(rank, target_cfg, draft_cfg)
        out_st = out_dir / f"rank{rank}.safetensors"
        out_meta = out_dir / f"rank{rank}_meta.json"
        tag = f"rank{rank}"
        rank_for_slice = rank

    # Cache last Hessian dict so consecutive jobs sharing the same Hessian reuse finalized Cholesky L!
    last_h_key = None
    last_h_data = None
    saved_tensors: dict[str, torch.Tensor] = {}
    meta: dict[str, dict] = {}
    t0 = time.time()
    proxy_errs = []
    rel_rmss = []

    for i, job in enumerate(jobs):
        h_key = job["hess"]
        if h_key != last_h_key:
            del last_h_data
            gc.collect()
            torch.cuda.empty_cache()
            last_h_data, _ = load_hessian(hess_dir, h_key, dev)
            last_h_key = h_key

        w = load_weight_for_job(job, rank_for_slice, target_r, draft_r)
        seed = 20261203 + hash((tag, job["key"])) % 1_000_000
        q_tens, info = quant_one(
            quantize_exl3, w, last_h_data, gpu_idx, seed, orig_m=job.get("orig_m")
        )
        del w
        key = job["key"]
        saved_tensors[f"{key}.trellis"] = q_tens["trellis"]
        saved_tensors[f"{key}.suh"] = q_tens["suh"]
        saved_tensors[f"{key}.svh"] = q_tens["svh"]
        if "hybrid_rows" in job:
            info["hybrid_rows"] = int(job["hybrid_rows"])
        if "expect_out_f" in job:
            info["expect_out_f"] = int(job["expect_out_f"])
        meta[key] = info
        if info["proxy_err"] >= 0:
            proxy_errs.append(info["proxy_err"])
        rel_rmss.append(info["rel_rms"])

        if (i + 1) % 25 == 0 or i == len(jobs) - 1 or job["key"] == "model.context_proj":
            elapsed = time.time() - t0
            rate = (i + 1) / max(elapsed, 1e-6)
            eta = (len(jobs) - i - 1) / max(rate, 1e-6)
            print(
                f"[{tag}] {i+1:3d}/{len(jobs)} {key:62s} "
                f"proxy={info['proxy_err']:.6f} rms={info['rel_rms']:.4f} "
                f"({elapsed:.0f}s, eta {eta:.0f}s)",
                flush=True,
            )

    save_file(saved_tensors, str(out_st))
    out_meta.write_text(json.dumps(meta, indent=2))
    mean_p = sum(proxy_errs) / max(len(proxy_errs), 1)
    max_p = max(proxy_errs) if proxy_errs else 0.0
    mean_r = sum(rel_rmss) / max(len(rel_rmss), 1)
    tot_gb = out_st.stat().st_size / (1024 ** 3)
    print(
        f"[{tag}] SAVED {out_st} ({tot_gb:.2f} GiB, {len(meta)} matrices) in {time.time()-t0:.1f}s | "
        f"mean_proxy={mean_p:.6f} max_proxy={max_p:.6f} mean_rel_rms={mean_r:.5f}",
        flush=True,
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["rank", "replicated"], required=True)
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--model-dir", default="/data/models/Kimi-K3.1-Pro")
    ap.add_argument("--draft-dir", default="/data/models/Kimi-K3.1-Pro-DSpark-preview")
    ap.add_argument("--hess-dir", default="/tmp/k31_hessians")
    ap.add_argument("--out-dir", default="/data/packs/k31-exl3-6bpw")
    ap.add_argument("--exl3-ext-dir", default="/data/cache/exllamav3-sm120")
    ap.add_argument("--exl3-repo-dir", default="/opt/exllamav3")
    args = ap.parse_args()
    return run_worker(args)


if __name__ == "__main__":
    sys.exit(main())
