#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check the actual D1 and tiered MoE Python adapters on a single B300.

Pass --model-dir for the dense gate (index and layer 0 only) and/or --q3mx-dir
for a quantized layer. The selected TP8 rank runs on the current CUDA device.
"""

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open

import d1_dense_runtime as d1
import q3mx_vllm_runtime as q3


def dense_weights(model_dir: Path, rank: int):
    mapping = json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]
    start = rank * 4224

    def proj(name: str):
        key = f"language_model.model.layers.0.mlp.{name}_proj.weight"
        with safe_open(model_dir / mapping[key], framework="pt", device="cpu") as weights:
            view = weights.get_slice(key)
            w = view[:, start:start + 4224] if name == "down" else view[start:start + 4224]
            return w.contiguous().cuda()

    yield "down", proj("down")
    yield "gate_up", torch.cat([proj("gate"), proj("up")])


def check_dense(model_dir: Path, rank: int, fmt: str) -> None:
    for name, weight in dense_weights(model_dir, rank):
        q = d1.D1QuantWeight.from_bf16(weight, fmt=fmt)
        shared = d1.D1SharedProjection(q, output_dtype=torch.float32)
        for t in (1, 8, 9, 24, 25, 64, 129):
            x = torch.randn(t, q.k_orig, dtype=torch.bfloat16, device="cuda")
            direct = torch.empty(t, q.n_orig, dtype=torch.bfloat16, device="cuda")
            q.run(x, direct)
            scratch = q.run(x)
            torch.testing.assert_close(scratch, direct, atol=0, rtol=0)
            fp32 = shared.run(x, torch.empty_like(direct, dtype=torch.float32))
            torch.testing.assert_close(fp32, direct.float(), atol=0, rtol=0)
            ref = (x @ weight.T).float()
            rel = ((direct.float() - ref).norm() / ref.norm()).item()
            if not rel < 0.10:
                raise AssertionError(f"{name} T={t}: rel_l2={rel}")
            if t in (8, 24, 129):
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                    captured = q.run(x)
                x.neg_()
                graph.replay()
                torch.testing.assert_close(captured, q.run(x, direct), atol=0, rtol=0)
            print(f"D1 {fmt} {name} T={t} rel_l2={rel:.6f}", flush=True)


def check_moe(q3mx_dir: Path, layer: int, rank: int) -> None:
    pe = q3.TieredPersistentExperts.from_q3mx_file(
        q3.shard_path_for(q3mx_dir, layer, rank), so_path=q3.resolve_q3mx_so_path()
    )
    adapter = q3.TieredPersistentExpertsAdapter(pe)
    for t in (1, 8, 24, 64, 65, 129):
        x = torch.randn(t, 7168, dtype=torch.bfloat16, device="cuda")[:, ::2]
        scores, ids = torch.randn(t, 896, device="cuda").topk(16)
        weights = scores.softmax(dim=-1)
        expanded = q3.run_tiered_moe_expanded(pe, x.contiguous(), ids.int())
        reduced = q3.run_tiered_moe_chunked(pe, x, ids, weights)
        ref = (expanded.view(t, 16, -1).float() * weights[..., None]).sum(1).bfloat16()
        uses_fast_prefill = t >= q3.q3mx_prefill_min_tokens() and q3.q3mx_prefill_fast_enabled() and pe.has_prefill_kernel()
        if uses_fast_prefill:
            # Native tcgen05 prefill uses CUDA FMA reduction (and non-split-K N_MMA=64) vs PyTorch sum / split-K decode.
            red_rel = ((reduced.float() - ref.float()).norm() / ref.float().norm().clamp(min=1e-8)).item()
            if not red_rel < 5e-3:
                raise AssertionError(f"Prefill weighted reduction T={t}: rel_l2={red_rel}")
        else:
            torch.testing.assert_close(reduced, ref, atol=0, rtol=0)
        if not expanded.isfinite().all() or not expanded.count_nonzero():
            raise AssertionError(f"Invalid MoE output T={t}")
        adapter.prepare(t, {}, torch.empty_like(expanded))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            captured = adapter.run(x, ids)
        graph.replay()
        if uses_fast_prefill:
            cap_rel = ((captured.float() - expanded.float()).norm() / expanded.float().norm().clamp(min=1e-8)).item()
            if not cap_rel < 1e-2:
                raise AssertionError(f"Prefill vs decode graph T={t}: rel_l2={cap_rel}")
        else:
            torch.testing.assert_close(captured, expanded, atol=0, rtol=0)
        print(f"MoE layer={layer} T={t}: expanded, weighted reduction and graph agree", flush=True)


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--q3mx-dir", type=Path)
    parser.add_argument("--layer", type=int, default=5)
    parser.add_argument("--rank", type=int, choices=range(8), default=0)
    parser.add_argument("--fmt", choices=("mxfp6", "mxfp8"), default="mxfp6")
    args = parser.parse_args()
    if not args.model_dir and not args.q3mx_dir:
        parser.error("provide --model-dir and/or --q3mx-dir")
    torch.manual_seed(9)
    with torch.cuda.stream(torch.cuda.Stream()):
        if args.model_dir:
            check_dense(args.model_dir, args.rank, args.fmt)
        if args.q3mx_dir:
            check_moe(args.q3mx_dir, args.layer, args.rank)
    torch.cuda.synchronize()


if __name__ == "__main__":
    main()
