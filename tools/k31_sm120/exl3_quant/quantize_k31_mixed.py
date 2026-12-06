#!/usr/bin/env python3
"""8-GPU parallel Mixed-Precision EXL3 (K in {4, 5, 6}, L=16, mul1, H128) Quantizer for Kimi-K3.1-Pro + DSpark.

Upgrades quantize_k31_6bpw.py with:
  - --tier {all6,conservative,balanced,aggressive-kda4} per-layer bitwidth allocation:
      * all6           : All 654 replaced linears at K=6 (baseline)
      * conservative   : Tier A — 69 KDA in_proj_qkvgfab -> K=5; 585 layers stay K=6 (-362.2 MiB/GPU, +1.88 MoE experts/layer)
      * balanced       : Tier B — 157 low-proxy input projections (KDA in_proj_qkvgfab, DSA g_proj/q_b_proj/wq_index,
                         L0.mlp.gate_up_proj, draft gate_up/q_b/fused_qkv_a) -> K=5; 497 sensitive layers stay K=6
                         (-453.1 MiB/GPU, +2.35 MoE experts/layer)
      * aggressive-kda4: Tier C (experimental; K=4 drops L1.kda g minRow to 22.3 dB) — 69 KDA -> K=4, rest K=6
  - --custom-bits-json : Optional JSON mapping family name or exact layer key -> int K in {4, 5, 6}
  - --patch-from DIR   : Fast incremental conversion from an existing EXL3 pack (e.g. /data/packs/k31-exl3-6bpw):
                         copies unchanged K=6 layers verbatim (0 re-quantization, saves 78-89% of jobs!) and ONLY
                         loads Hessians & re-quantizes layers whose bitrate changed.
  - --dry-run          : Print exact per-layer plan, VRAM savings, and copy/quantize counts without writing output.
  - Records `"bits": K` in every entry of `rank{r}_meta.json` and `replicated_meta.json` (100% backward compatible
    with k31_exl3_linear_sm120.py which dispatches K in {4,5,6} directly from `trellis.shape[-1]` = 64/80/96!).

Example (8-GPU incremental Tier B balanced patch from existing 6bpw pack):
  python3 quantize_k31_mixed.py --mode replicated --tier balanced --patch-from /data/packs/k31-exl3-6bpw --out-dir /data/packs/k31-exl3-mixed-tierB
  for r in 0 1 2 3 4 5 6 7; do
    CUDA_VISIBLE_DEVICES=$r python3 quantize_k31_mixed.py --mode rank --rank $r --tier balanced \\
      --patch-from /data/packs/k31-exl3-6bpw --out-dir /data/packs/k31-exl3-mixed-tierB &
  done; wait
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
import types
from collections import Counter
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

VALID_BITS = (4, 5, 6)

# Sensitive output-to-residual / MoE / context layers ALWAYS remain at K=6 under conservative & balanced tiers.
TIER_FAMILY_BITS: dict[str, dict[str, int]] = {
    "all6": {},
    "conservative": {
        "kda.in_proj_qkvgfab": 5,
    },
    "balanced": {
        "kda.in_proj_qkvgfab": 5,
        "dsa.g_proj": 5,
        "dsa.q_b_proj": 5,
        "dsa.wq_index": 5,
        "L0.mlp.gate_up_proj": 5,
        "draft.mlp.gate_up_proj": 5,
        "draft.q_b_proj": 5,
        "draft.fused_qkv_a_proj": 5,
    },
    "aggressive-kda4": {
        "kda.in_proj_qkvgfab": 4,
    },
}


def classify_layer_family(key: str, kda_0: set[int]) -> str:
    if key == "model.context_proj":
        return "draft.context_proj"
    if key.startswith("model.layers."):
        if key.endswith(".self_attn.fused_qkv_a_proj"):
            return "draft.fused_qkv_a_proj"
        if key.endswith(".self_attn.q_b_proj"):
            return "draft.q_b_proj"
        if key.endswith(".self_attn.o_proj"):
            return "draft.o_proj"
        if key.endswith(".mlp.gate_up_proj"):
            return "draft.mlp.gate_up_proj"
        if key.endswith(".mlp.down_proj"):
            return "draft.mlp.down_proj"
    if key.startswith("language_model.model.layers."):
        parts = key.split(".")
        layer_id = int(parts[3])
        suffix = ".".join(parts[4:])
        if suffix == "self_attn.in_proj_qkvgfab":
            return "kda.in_proj_qkvgfab"
        if suffix == "self_attn.g_proj":
            return "dsa.g_proj"
        if suffix == "self_attn.q_b_proj":
            return "dsa.q_b_proj"
        if suffix == "self_attn.fused_qkv_a_proj":
            return "dsa.fused_qkv_a_proj"
        if suffix == "self_attn.dsa_indexer.wq_index":
            return "dsa.wq_index"
        if suffix == "self_attn.o_proj":
            return "kda.o_proj" if layer_id in kda_0 else "dsa.o_proj"
        if suffix == "mlp.gate_up_proj":
            return f"L{layer_id}.mlp.gate_up_proj"
        if suffix == "mlp.down_proj":
            return f"L{layer_id}.mlp.down_proj"
        if suffix == "block_sparse_moe.shared_experts.gate_up_proj":
            return "moe.shared.gate_up_proj"
        if suffix == "block_sparse_moe.shared_experts.down_proj":
            return "moe.shared.down_proj"
        if suffix == "block_sparse_moe.routed_expert_down_proj":
            return "moe.routed_down_proj"
        if suffix == "block_sparse_moe.routed_expert_up_proj":
            return "moe.routed_up_proj"
    raise ValueError(f"Unrecognized layer key for family classification: {key}")


def resolve_bits(key: str, family: str, tier: str, custom_map: dict[str, int]) -> int:
    if key in custom_map:
        bits = int(custom_map[key])
    elif family in custom_map:
        bits = int(custom_map[family])
    else:
        bits = int(TIER_FAMILY_BITS[tier].get(family, 6))
    if bits not in VALID_BITS:
        raise ValueError(f"Unsupported EXL3 bitwidth K={bits} for {key} ({family}); expected one of {VALID_BITS}")
    return bits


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
    bits: int,
    orig_m: int | None = None,
) -> tuple[dict[str, torch.Tensor], dict]:
    """Quantize W [M, K] (PyTorch Linear layout) -> EXL3 K in {4,5,6} mul1 M-major tiles."""
    assert bits in VALID_BITS, f"Unsupported bits={bits}"
    m_orig, k = int(w_mk.shape[0]), int(w_mk.shape[1])
    if orig_m is None:
        orig_m = m_orig
    pad_m = ((m_orig + 127) // 128) * 128
    assert k % 128 == 0, f"K={k} not multiple of 128"
    if pad_m != m_orig:
        w_pad = torch.zeros((pad_m, k), dtype=torch.float32)
        w_pad[:m_orig, :] = w_mk.float()
    else:
        w_pad = w_mk.float()
    w_km = w_pad.T.contiguous()
    w_norm_ref = w_pad[:orig_m].norm().item()

    qargs = {
        "K": int(bits),
        "mul1": True,
        "devices": [gpu_idx],
        "seed": seed,
        "sigma_reg": 0.025,
        "apply_out_scales": None,
    }
    w_q_km, proxy_err, tensors = quantize_exl3(
        w_km, h_data, qargs, return_weight_q=True, verbose=False
    )
    diff_norm = (w_q_km.cpu().T[:orig_m] - w_pad[:orig_m]).norm().item()
    rel_rms = diff_norm / max(w_norm_ref, 1e-12)
    # Transpose trellis from [K//16, M//16, 16*K] -> [M//16, K//16, 16*K] int16 for contiguous K-walk!
    tr_mk = tensors["trellis"].permute(1, 0, 2).contiguous().to(dtype=torch.int16, device="cpu")
    assert tr_mk.shape == (pad_m // 16, k // 16, 16 * bits), f"Unexpected trellis shape {tr_mk.shape}"
    suh = tensors["suh"].contiguous().to(dtype=torch.float16, device="cpu")
    svh = tensors["svh"].contiguous().to(dtype=torch.float16, device="cpu")
    del w_q_km, tensors
    info = {
        "bits": int(bits),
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
    dsa_layers = {x - 1 for x in target_cfg["linear_attn_config"]["full_attn_layers"]}
    kda_0 = {x - 1 for x in kda_layers}
    num_layers = int(target_cfg["num_hidden_layers"])
    num_draft = int(draft_cfg["num_hidden_layers"])

    jobs: list[dict] = []

    for L in range(num_layers):
        p = f"language_model.model.layers.{L}"
        if L in kda_0:
            jobs.append({
                "key": f"{p}.self_attn.in_proj_qkvgfab",
                "hess": f"L{L}.attn_in",
                "src": "target_kda_qkvg",
                "layer": L,
                "hybrid_rows": 6144,
            })
            jobs.append({
                "key": f"{p}.self_attn.o_proj",
                "hess": f"r{rank}.L{L}.o_in",
                "src": "target_row",
                "ckpt": f"{p}.self_attn.o_proj.weight",
                "cols": (rank * 1536, (rank + 1) * 1536),
            })
        else:
            assert L in dsa_layers
            jobs.append({
                "key": f"{p}.self_attn.g_proj",
                "hess": f"L{L}.attn_in",
                "src": "target_col",
                "ckpt": f"{p}.self_attn.g_proj.weight",
                "rows": (rank * 1536, (rank + 1) * 1536),
            })
            jobs.append({
                "key": f"{p}.self_attn.q_b_proj",
                "hess": f"L{L}.q_a_norm_in",
                "src": "target_col",
                "ckpt": f"{p}.self_attn.q_b_proj.weight",
                "rows": (rank * 2304, (rank + 1) * 2304),
            })
            jobs.append({
                "key": f"{p}.self_attn.o_proj",
                "hess": f"r{rank}.L{L}.o_in",
                "src": "target_row",
                "ckpt": f"{p}.self_attn.o_proj.weight",
                "cols": (rank * 1536, (rank + 1) * 1536),
            })

        if L == 0:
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
    model_dir = Path(args.model_dir)
    draft_dir = Path(args.draft_dir)
    hess_dir = Path(args.hess_dir)
    out_dir = Path(args.out_dir)

    target_cfg = json.loads((model_dir / "config.json").read_text())["text_config"]
    draft_cfg = json.loads((draft_dir / "config.json").read_text())
    kda_0 = {x - 1 for x in target_cfg["linear_attn_config"]["kda_layers"]}

    custom_map: dict[str, int] = {}
    if args.custom_bits_json:
        custom_map = json.loads(Path(args.custom_bits_json).read_text())

    if args.mode == "replicated":
        jobs = build_replicated_jobs(target_cfg, draft_cfg)
        st_name = "replicated.safetensors"
        meta_name = "replicated_meta.json"
        tag = "replicated"
        rank_for_slice = 0
    else:
        rank = int(args.rank)
        jobs = build_jobs_for_rank(rank, target_cfg, draft_cfg)
        st_name = f"rank{rank}.safetensors"
        meta_name = f"rank{rank}_meta.json"
        tag = f"rank{rank}"
        rank_for_slice = rank

    # Annotate every job with family + target bitwidth
    for job in jobs:
        fam = classify_layer_family(job["key"], kda_0)
        job["family"] = fam
        job["bits"] = resolve_bits(job["key"], fam, args.tier, custom_map)

    if args.limit_jobs is not None and args.limit_jobs > 0:
        jobs = jobs[: args.limit_jobs]

    # Optional --patch-from source pack
    patch_sf = None
    patch_meta: dict[str, dict] = {}
    if args.patch_from:
        patch_dir = Path(args.patch_from)
        patch_st_path = patch_dir / st_name
        patch_meta_path = patch_dir / meta_name
        if not patch_st_path.is_file() or not patch_meta_path.is_file():
            raise FileNotFoundError(
                f"--patch-from missing {patch_st_path} or {patch_meta_path}"
            )
        patch_meta = json.loads(patch_meta_path.read_text())
        patch_sf = safe_open(str(patch_st_path), framework="pt", device="cpu")

    # Classify copy vs quantize plan
    n_copy = 0
    n_quant = 0
    bits_hist: Counter[int] = Counter()
    fam_quant_hist: Counter[str] = Counter()
    for job in jobs:
        key = job["key"]
        bits_hist[job["bits"]] += 1
        can_copy = False
        if patch_sf is not None and key in patch_meta and f"{key}.trellis" in patch_sf.keys():
            tr_shape = patch_sf.get_slice(f"{key}.trellis").get_shape()
            src_bits = int(tr_shape[-1]) // 16
            if src_bits == job["bits"]:
                can_copy = True
        job["action"] = "copy" if can_copy else "quant"
        if can_copy:
            n_copy += 1
        else:
            n_quant += 1
            fam_quant_hist[f"{job['family']}@K{job['bits']}"] += 1

    print(
        f"[{tag}] tier={args.tier} | total={len(jobs)} jobs | bits={dict(sorted(bits_hist.items()))} | "
        f"copy_verbatim={n_copy} ({100.0*n_copy/max(len(jobs),1):.1f}%) | requantize={n_quant}",
        flush=True,
    )
    if fam_quant_hist:
        print(f"[{tag}] requantize breakdown: {dict(sorted(fam_quant_hist.items()))}", flush=True)

    if args.dry_run:
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)
    out_st = out_dir / st_name
    out_meta = out_dir / meta_name

    # Only initialize CUDA + exllamav3 + checkpoint readers if at least 1 layer requires quantization!
    quantize_exl3 = None
    dev = None
    gpu_idx = 0
    target_r = None
    draft_r = None
    if n_quant > 0:
        quantize_exl3 = setup_exllamav3_quant(args.exl3_ext_dir, args.exl3_repo_dir)
        dev = torch.device(f"cuda:{gpu_idx}")
        torch.cuda.set_device(dev)
        target_r = CheckpointReader(model_dir)
        draft_r = CheckpointReader(draft_dir)

    last_h_key = None
    last_h_data = None
    saved_tensors: dict[str, torch.Tensor] = {}
    meta: dict[str, dict] = {}
    t0 = time.time()
    proxy_errs = []
    rel_rmss = []
    done_quant = 0

    for i, job in enumerate(jobs):
        key = job["key"]
        bits = int(job["bits"])

        if job["action"] == "copy":
            saved_tensors[f"{key}.trellis"] = patch_sf.get_tensor(f"{key}.trellis").contiguous()
            saved_tensors[f"{key}.suh"] = patch_sf.get_tensor(f"{key}.suh").contiguous()
            saved_tensors[f"{key}.svh"] = patch_sf.get_tensor(f"{key}.svh").contiguous()
            info = dict(patch_meta[key])
            info["bits"] = bits
            meta[key] = info
            if info.get("proxy_err", -1.0) >= 0:
                proxy_errs.append(float(info["proxy_err"]))
            if "rel_rms" in info:
                rel_rmss.append(float(info["rel_rms"]))
            continue

        h_key = job["hess"]
        if h_key != last_h_key:
            del last_h_data
            gc.collect()
            torch.cuda.empty_cache()
            last_h_data, _ = load_hessian(hess_dir, h_key, dev)
            last_h_key = h_key

        w = load_weight_for_job(job, rank_for_slice, target_r, draft_r)
        seed = 20261203 + hash((tag, key)) % 1_000_000
        q_tens, info = quant_one(
            quantize_exl3, w, last_h_data, gpu_idx, seed, bits=bits, orig_m=job.get("orig_m")
        )
        del w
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
        done_quant += 1

        if done_quant % 15 == 0 or done_quant == n_quant or key == "model.context_proj":
            elapsed = time.time() - t0
            rate = done_quant / max(elapsed, 1e-6)
            eta = (n_quant - done_quant) / max(rate, 1e-6)
            print(
                f"[{tag}] quant {done_quant:3d}/{n_quant} (job {i+1:3d}/{len(jobs)}) K={bits} {key:56s} "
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
        f"[{tag}] SAVED {out_st} ({tot_gb:.3f} GiB, {len(meta)} matrices, bits={dict(sorted(bits_hist.items()))}, "
        f"copied={n_copy}, quant={done_quant}) in {time.time()-t0:.1f}s | "
        f"mean_proxy={mean_p:.6f} max_proxy={max_p:.6f} mean_rel_rms={mean_r:.5f}",
        flush=True,
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Mixed-precision EXL3 (K in {4,5,6}) quantizer for Kimi-K3.1-Pro + DSpark")
    ap.add_argument("--mode", choices=["rank", "replicated"], required=True)
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--tier", choices=list(TIER_FAMILY_BITS.keys()), default="balanced")
    ap.add_argument("--custom-bits-json", default=None, help="Optional JSON file overriding bits per family or exact key")
    ap.add_argument("--patch-from", default=None, help="Existing EXL3 pack dir to copy unchanged layers verbatim (e.g. /data/packs/k31-exl3-6bpw)")
    ap.add_argument("--model-dir", default="/data/models/Kimi-K3.1-Pro")
    ap.add_argument("--draft-dir", default="/data/models/Kimi-K3.1-Pro-DSpark-preview")
    ap.add_argument("--hess-dir", default="/tmp/k31_hessians")
    ap.add_argument("--out-dir", default="/data/packs/k31-exl3-mixed")
    ap.add_argument("--exl3-ext-dir", default="/data/cache/exllamav3-sm120")
    ap.add_argument("--exl3-repo-dir", default="/opt/exllamav3")
    ap.add_argument("--dry-run", action="store_true", help="Print plan and exit without writing files")
    ap.add_argument("--limit-jobs", type=int, default=None, help="Optional limit on number of jobs (for testing)")
    args = ap.parse_args()
    return run_worker(args)


if __name__ == "__main__":
    sys.exit(main())
