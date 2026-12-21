#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""4-GPU parallel EXL3 MUL1 Hessian-calibrated quantizer for NemoChonk-Flash-422B-A24B-Preview.

Quantizes ALL 636 dense linears into standard EXL3 MUL1 sidecar pack (`NemoChonk-Flash-422B-A24B-EXL3-Trunk-d7v6`, ~13.20 GiB):
  - K=7 (412 trunk linears): GDP wq/wk/wv/wo_gate/wo, DSA wq/wk/wv/wo/indexer.wq_b,
    shared_experts w1/w2, dense ffn w1/w2, routed_expert_down_proj/up_proj
  - K=6 (224 linears): Pixtral vision_encoder (30 layers), patch_merger, vision_language_adapter,
    output (lm_head), and MTP dense layers (mtp_linear, mtp_layers.0.*)

Output layout matches Exl3FlashCheckpoint / Exl3NanoCheckpoint / exllamav3_ext natively:
  <key>.trellis : int16 [in/16, out/16, 16*K]
  <key>.suh     : float16 [in]
  <key>.svh     : float16 [out]
  <key>.mul1    : int32 scalar marker
written across sharded safetensors + `model.safetensors.index.json` + `quant_report.json`.
"""
from __future__ import annotations

import argparse
import gc
import json
import multiprocessing as mp
import os
import sys
import time
import types
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def setup_exllamav3_quant(repo_dir: str):
    if repo_dir not in sys.path:
        sys.path.insert(0, repo_dir)
    from exllamav3.ext import exllamav3_ext  # noqa: F401
    from exllamav3.modules.quant.exl3_lib.quantize import (
        codebook_markers,
        quantize_exl3,
    )
    return quantize_exl3, codebook_markers


def discover_jobs(model_dir: Path, key_to_hess: dict[str, str]) -> list[dict]:
    idx = json.loads((model_dir / "consolidated.safetensors.index.json").read_text(encoding="utf-8"))
    wmap = idx["weight_map"]
    jobs: list[dict] = []
    for k, fn in sorted(wmap.items()):
        if not k.endswith(".weight") or ".experts." in k or k == "tok_embeddings.weight":
            continue
        stem = k[:-7]
        if stem not in key_to_hess:
            continue
        is_k6 = (
            stem == "output"
            or stem.startswith(("vision_encoder.", "patch_merger.", "vision_language_adapter.", "mtp_"))
        )
        bits = 6 if is_k6 else 7
        jobs.append({
            "key": stem,
            "tensor_name": k,
            "shard_file": fn,
            "hess_key": key_to_hess[stem],
            "bits": bits,
        })
    return jobs


def worker_main(
    worker_id: int,
    gpu_idx: int,
    jobs: list[dict],
    model_dir: str,
    hess_dir: str,
    out_dir: str,
    exl3_repo: str,
    max_proxy_err: float = 3e-4,
):
    torch.cuda.set_device(gpu_idx)
    dev = torch.device(f"cuda:{gpu_idx}")
    quantize_exl3, codebook_markers = setup_exllamav3_quant(exl3_repo)
    mul1_marker = codebook_markers({"mul1": True})["mul1"].cpu()

    mpath = Path(model_dir)
    hpath = Path(hess_dir)
    opath = Path(out_dir)

    # Group jobs by hess_key so each Hessian is finalized (Cholesky + Hadamard) ONCE and reused across all shards!
    by_hess: dict[str, list[dict]] = {}
    for j in jobs:
        by_hess.setdefault(j["hess_key"], []).append(j)

    handles: dict[str, object] = {}

    def get_w(shard_file: str, tensor_name: str) -> torch.Tensor:
        h = handles.get(shard_file)
        if h is None:
            h = safe_open(str(mpath / shard_file), framework="pt", device="cpu")
            handles[shard_file] = h
        return h.get_tensor(tensor_name)

    shard_tensors: dict[str, torch.Tensor] = {}
    shard_bytes = 0
    shard_idx = 0
    max_shard_bytes = int(3.5 * 1024**3)
    weight_map: dict[str, str] = {}
    reports: list[dict] = []

    def flush_shard():
        nonlocal shard_tensors, shard_bytes, shard_idx
        if not shard_tensors:
            return
        fname = f"exl3-w{worker_id}-{shard_idx:03d}.safetensors"
        save_file(shard_tensors, str(opath / fname))
        for tk in shard_tensors:
            weight_map[tk] = fname
        shard_tensors = {}
        shard_bytes = 0
        shard_idx += 1

    t_start = time.time()
    done_cnt = 0
    total_cnt = len(jobs)

    for hkey, group in by_hess.items():
        hp = hpath / f"{hkey}.pt"
        if hp.is_file():
            hd = torch.load(str(hp), map_location="cpu", weights_only=True)
            h_mean = hd["H_mean"].to(device=dev, dtype=torch.float32)
            cnt = int(hd["count"])
            del hd
        else:
            # Fallback to identity if missing (should not happen)
            w0 = get_w(group[0]["shard_file"], group[0]["tensor_name"])
            k_dim = int(w0.shape[1])
            h_mean = torch.eye(k_dim, dtype=torch.float32, device=dev)
            cnt = 0

        h_data = {
            "H": h_mean,
            "count": 1 if cnt > 0 else 0,
            "num_total": cnt,
            "finalized": False,
            "device": dev,
            "first_key": hkey,
        }

        for j in group:
            key = j["key"]
            bits = int(j["bits"])
            w_mk = get_w(j["shard_file"], j["tensor_name"]).float()  # [out, in]
            out_f, in_f = int(w_mk.shape[0]), int(w_mk.shape[1])
            assert out_f % 128 == 0 and in_f % 128 == 0, f"{key}: shape {w_mk.shape} not 128-aligned"
            w_km = w_mk.T.contiguous()  # [in, out]
            w_norm = float(w_mk.norm().item())
            del w_mk

            qargs = {
                "K": bits,
                "mul1": True,
                "devices": [gpu_idx],
                "seed": 1337 + (abs(hash(key)) % 100000),
                "sigma_reg": 0.025,
                "apply_out_scales": None,
            }
            t0 = time.time()
            w_q_km, proxy_err, tensors = quantize_exl3(
                w_km, h_data, qargs, return_weight_q=True, verbose=False
            )
            dt = time.time() - t0
            rel_rms = float((w_q_km.cpu() - w_km).norm().item() / max(w_norm, 1e-12))
            del w_q_km, w_km

            tr = tensors["trellis"].contiguous().to(dtype=torch.int16, device="cpu")
            suh = tensors["suh"].contiguous().to(dtype=torch.float16, device="cpu")
            svh = tensors["svh"].contiguous().to(dtype=torch.float16, device="cpu")
            del tensors

            pe_val = float(proxy_err) if proxy_err is not None else -1.0
            # Skip standalone unfused Muon FFN outliers whose proxy_err exceeds max_proxy_err (leave in lossless BF16!)
            is_unfused_outlier = (
                pe_val > max_proxy_err
                and (key == "mtp_linear" or key.endswith((".shared_experts.w1", ".ffn.ffn.w1")))
            )
            if not is_unfused_outlier:
                shard_tensors[f"{key}.trellis"] = tr
                shard_tensors[f"{key}.suh"] = suh
                shard_tensors[f"{key}.svh"] = svh
                shard_tensors[f"{key}.mul1"] = mul1_marker.clone()
                shard_bytes += tr.nbytes + suh.nbytes + svh.nbytes + 4

            reports.append({
                "key": key,
                "bits": bits,
                "in": in_f,
                "out": out_f,
                "proxy_err": pe_val,
                "rel_rms": rel_rms,
                "hess_count": cnt,
                "kept_exl3": not is_unfused_outlier,
                "sec": round(dt, 2),
            })
            done_cnt += 1
            if done_cnt % 15 == 0 or done_cnt == total_cnt or out_f >= 15360 or in_f >= 11264:
                print(
                    f"[w{worker_id}/gpu{gpu_idx}] {done_cnt:3d}/{total_cnt} {key} "
                    f"({in_f}->{out_f} K={bits}) proxy={reports[-1]['proxy_err']:.3e} "
                    f"rms={rel_rms:.4f} ({dt:.1f}s, elapsed {time.time()-t_start:.0f}s)",
                    flush=True,
                )
            if shard_bytes >= max_shard_bytes:
                flush_shard()

        # Free finalized Hessian for this group immediately
        h_data.clear()
        del h_mean
        torch.cuda.empty_cache()
        gc.collect()

    flush_shard()
    (opath / f".worker_{worker_id}_meta.json").write_text(
        json.dumps({"weight_map": weight_map, "reports": reports}, indent=2),
        encoding="utf-8",
    )
    print(f"[w{worker_id}/gpu{gpu_idx}] FINISHED {done_cnt} linears in {time.time()-t_start:.1f}s", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--exl3-repo", type=str, default="/opt/exllamav3")
    ap.add_argument("--num-gpus", type=int, default=4)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    k2h = json.loads((args.work_dir / "key_to_hess.json").read_text(encoding="utf-8"))["key_to_hess"]
    all_jobs = discover_jobs(args.model_dir, k2h)
    print(f"[quant] Discovered {len(all_jobs)} EXL3 jobs across {args.num_gpus} GPUs", flush=True)

    # Assign Hessian groups to GPUs balanced by total weight size (largest-first bin packing)
    idx = json.loads((args.model_dir / "consolidated.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    # Estimate cost per hess_key by #jobs and special heavy keys (output, dense w2)
    by_h: dict[str, list[dict]] = {}
    for j in all_jobs:
        by_h.setdefault(j["hess_key"], []).append(j)

    def group_cost(g: list[dict]) -> float:
        c = 0.0
        for j in g:
            if j["key"] == "output":
                c += 25.0
            elif "ffn.ffn.w2" in j["key"]:
                c += 18.0
            elif "ffn.ffn.w1" in j["key"] or "mtp_linear" in j["key"]:
                c += 8.0
            elif "shared_experts" in j["key"] or "attention.wk" in j["key"]:
                c += 3.0
            else:
                c += 1.0
        return c

    groups = sorted(by_h.values(), key=group_cost, reverse=True)
    buckets: list[list[dict]] = [[] for _ in range(args.num_gpus)]
    loads = [0.0] * args.num_gpus
    for g in groups:
        b = min(range(args.num_gpus), key=lambda i: loads[i])
        buckets[b].extend(g)
        loads[b] += group_cost(g)

    for i in range(args.num_gpus):
        print(f"  GPU {i}: {len(buckets[i])} linears (est cost {loads[i]:.1f})", flush=True)

    mp.set_start_method("spawn", force=True)
    procs = []
    t0 = time.time()
    for i in range(args.num_gpus):
        p = mp.Process(
            target=worker_main,
            args=(i, i, buckets[i], str(args.model_dir), str(args.work_dir / "hessians"), str(args.out_dir), args.exl3_repo),
        )
        p.start()
        procs.append(p)

    for p in procs:
        p.join()
        assert p.exitcode == 0, f"Worker process failed with exitcode={p.exitcode}"

    # Merge shard index & report
    merged_wm: dict[str, str] = {}
    all_rep: list[dict] = []
    for i in range(args.num_gpus):
        mp_file = args.out_dir / f".worker_{i}_meta.json"
        d = json.loads(mp_file.read_text(encoding="utf-8"))
        merged_wm.update(d["weight_map"])
        all_rep.extend(d["reports"])
        mp_file.unlink()

    tot_bytes = sum(p.stat().st_size for p in args.out_dir.glob("exl3-*.safetensors"))
    (args.out_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": tot_bytes}, "weight_map": merged_wm}, indent=2),
        encoding="utf-8",
    )

    k7_errs = [r["proxy_err"] for r in all_rep if r["bits"] == 7 and r["proxy_err"] >= 0]
    k6_errs = [r["proxy_err"] for r in all_rep if r["bits"] == 6 and r["proxy_err"] >= 0]
    summary = {
        "total_linears": len(all_rep),
        "k7_count": len(k7_errs),
        "k7_mean_proxy_err": sum(k7_errs) / max(1, len(k7_errs)),
        "k7_max_proxy_err": max(k7_errs) if k7_errs else -1.0,
        "k6_count": len(k6_errs),
        "k6_mean_proxy_err": sum(k6_errs) / max(1, len(k6_errs)),
        "k6_max_proxy_err": max(k6_errs) if k6_errs else -1.0,
        "total_bytes": tot_bytes,
        "total_gib": round(tot_bytes / 1024**3, 3),
        "elapsed_sec": round(time.time() - t0, 1),
        "reports": all_rep,
    }
    (args.out_dir / "quant_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"[quant] DONE: {len(all_rep)} linears, {tot_bytes/1024**3:.3f} GiB in {time.time()-t0:.1f}s | "
        f"K7 mean proxy={summary['k7_mean_proxy_err']:.3e} (max {summary['k7_max_proxy_err']:.3e}) | "
        f"K6 mean proxy={summary['k6_mean_proxy_err']:.3e} (max {summary['k6_max_proxy_err']:.3e})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
