"""b12x's compact W4A8 micro path with SiTU (patch_flashinfer_b12x_compact_situ.py) in the Kimi-K3.1-Pro geometry, on
one sm_120 GPU: does it compile and run, how far is it from b12x's own (dynamic) SiTU path, and the dumps and tables
the CPU expert kernel is compared with.

NOT YET RUN: written against the sources of FlashInfer 0.7.3 and vLLM's b12x backend; first run = first debugging.
Without a GPU: the kernels it launches compile for sm_120 (compile_offline.py), and b12x accepts the preparation
and planning calls it makes (the same calls run on host tensors from ../cpu_tier/b12x_layout_probe.py and under
b12x's offline compile target from compile_offline.py).

    python3 test_compact_situ.py --out <dir> [--experts 32] [--tokens 1,8] [--tp 8] [--fast-math 1] [--seed 7]
        [--device 0] [--skip-dynamic] [--unrouted-tokens 24,128]

Runs in the serving image with the two SiTU patches applied (a few seconds of one GPU per token count, plus kernel
compiles):

  1. E random expert slices in the checkpoint's layout (the hybrid's records, ../cpu_moe/k31_mxfp4.py: K = 3584,
     I = 384 rows at TP8, [gate; up] order, -0 canonicalized) are prepared by b12x the way vLLM's B12xExperts
     prepares a layer (w4a8_mx, fp4_e8m0_k32, w31, SiTU).
  2. Per token count M: b12x's planned path as vLLM runs it (plan / bind / run: the dynamic kernel for SiTU) and the
     compact path, launch_w4a8_compact_micro(..., activation="situ"), on the same prepared weights, tokens and
     routing. Reported: each path against b12x's float oracle of these experts (its tests' bound: cosine above
     0.998 - which of the two is off, if one is), and cosine and the largest difference between the two layer
     outputs (not expected to be identical: the compact path rounds the projections to bf16 before the activation
     and sums FC1's blocks differently); the compact path twice = the same bits; a route with id -1 = a zero row
     and nothing else moves.
  3. The SiTU tables of this GPU, from a kernel with the activation kernel's expression on all 65,536 bf16
     patterns, and b12x's 256-entry MXFP8 output-scale table: <out>/tables/.
  4. <out>/case_m<M>.npz + records.npy: the compact path's quantized tokens, projections, requantized
     intermediate and route rows per pair, in the layouts compare_compact_situ.py reads.
  5. Last (the files above are written by then): b12x's planned path with unrouted pairs (id -1) at prefill-sized
     calls, which the hybrid's streamed prefill relies on - runs on disjoint subsets of a call's routes, each into
     a buffer that held other values, must add up to the run on all routes, and a run without any route must leave
     zeros. With 32 experts, 24 tokens take the dynamic kernel's 16-row tiles and 128 tokens its 64-row tiles.

Then, on any host with the CPU kernel built:  python compare_compact_situ.py --dir <out>   (bit for bit).
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "cpu_moe"))
import k31_mxfp4 as K  # noqa: E402

TOPK = K.TOPK
ORACLE_COSINE = 0.998   # what b12x's tests require of its kernels against its float oracle


def hidden_bits(T: int, rng: np.random.Generator) -> np.ndarray:
    """bf16 patterns [T, 3584] of a synthetic expert input: normal, with a few dozen large channels."""
    x = rng.standard_normal((T, K.LATENT)).astype(np.float32)
    heavy = rng.permutation(K.LATENT)[:48]
    x[:, heavy] *= 12.0
    x[:, heavy[:4]] *= 8.0
    u = x.view(np.uint32).astype(np.uint64)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def bf16_tensor(bits: np.ndarray, device) -> torch.Tensor:
    return torch.from_numpy(bits.view(np.int16).copy()).to(device).view(torch.bfloat16)


def bf16_bits(t: torch.Tensor) -> np.ndarray:
    return t.contiguous().view(torch.int16).cpu().numpy().view(np.uint16)


def prepare(records: np.ndarray, tp: int, device):
    """The records as b12x's prepared experts (the calls of vLLM's B12xExperts._prepare_experts)."""
    from b12x.moe import fused_moe

    E, ir = records.shape[0], K.inter_r(tp)
    parts = [K.split_record(records[e], tp) for e in range(E)]
    w13 = torch.from_numpy(np.stack([np.concatenate([p["w1n"], p["w3n"]], axis=0) for p in parts])).to(device)
    w13s = torch.from_numpy(np.stack([np.concatenate([p["w1s"], p["w3s"]], axis=0) for p in parts])).to(device)
    w2 = torch.from_numpy(np.stack([p["w2n"] for p in parts])).to(device)
    w2s = torch.from_numpy(np.stack([p["w2s"] for p in parts])).to(device)
    assert w13.shape == (E, 2 * ir, K.LATENT // 2) and w2.shape == (E, K.LATENT, ir // 2)
    ones = torch.ones(E, dtype=torch.float32, device=device)
    logical = (w13.clone(), w13s.clone(), w2.clone(), w2s.clone())   # the preparation reuses its inputs' storage
    plan = fused_moe.plan_weights(quant_modes="w4a8_mx", source_format="fp4_e8m0_k32", activation="situ",
                                  params_dtype=torch.bfloat16, num_experts=E, hidden_size=K.LATENT, intermediate_size=ir,
                                  w13_layout="w31")
    prepared = fused_moe.prepare_weights(plan=plan, w1_fp4=w13, w1_blockscale=w13s, w1_global_scale=ones, a1_gscale=ones,
                                         w2_fp4=w2, w2_blockscale=w2s, w2_global_scale=ones, a2_gscale=ones,
                                         params_dtype=torch.bfloat16)
    return prepared, ones, logical


def oracle(logical, ones, x, ids, weights, tp: int) -> torch.Tensor:
    """b12x's float model of W4A8-MX experts with SiTU on the same slices, tokens and routing (fp32 [M, 3584]): what
    b12x's own tests hold its kernels to (cosine above 0.998). A route with id -1 matches no expert."""
    from b12x.moe._shared.kernels.reference import moe_reference_w4a8_mx

    w13, w13s, w2, w2s = logical
    return moe_reference_w4a8_mx(x.float(), w13, w13s, None, ones, w2, w2s, None, ones, ids, weights, w13.shape[0], K.LATENT,
                                 K.inter_r(tp), activation="situ", w13_layout="w31")


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(torch.nn.functional.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0))


class Planned:
    """b12x's planned path at one token count, as vLLM's B12xExperts.apply runs it: for SiTU the dynamic kernel."""

    def __init__(self, prepared, M: int, device):
        from b12x.moe import fused_moe

        self.fused_moe, self.prepared, self.M = fused_moe, prepared, M
        self.plan = fused_moe.plan(fused_moe.Caps(max_tokens=M, num_topk=TOPK, device=device, weight_plan=prepared.plan,
                                                  core_token_counts=(M,), route_num_experts=0, quant_mode="w4a8_mx",
                                                  apply_router_weight_on_input=False, swiglu_limit=None, swiglu_alpha=None,
                                                  swiglu_beta=None, frozen=True))
        specs = self.plan.scratch_specs()
        assert len(specs) == 1 and specs[0].dtype == torch.uint8
        self.scratch = torch.empty((int(specs[0].shape[0]),), dtype=torch.uint8, device=device)
        print(f"    planned path at {M} tokens: {type(self.plan).__name__}, implementation "
              f"{getattr(self.plan, 'implementation', '?')!r}", flush=True)

    def run(self, x, ids, weights, fill: float = 0.0) -> torch.Tensor:
        """The layer output; the output buffer holds `fill` before the run (the serving path reuses its buffers)."""
        out = torch.full((self.M, K.LATENT), fill, dtype=torch.bfloat16, device=x.device)
        binding = self.fused_moe.bind(self.plan, scratch=self.scratch, a=x, experts=self.prepared, topk_weights=weights, topk_ids=ids,
                                      output=out, input_scales_static=True, unit_scale_contract=False)
        self.fused_moe.run(binding=binding)
        torch.cuda.synchronize()
        return out


def unrouted_check(prepared, M: int, E: int, rng: np.random.Generator, device) -> bool:
    """The planned path with unrouted pairs (id -1) at a prefill-sized call - what the hybrid's streamed prefill relies
    on: the run on the resident experts and the streamed rounds are planned runs on disjoint subsets of a call's
    routes, every other route -1, into a reused buffer, and their outputs are added. Three runs on a random 60 / 30 /
    10 % split of the routes, each into a buffer that held other values, must add up (as bf16 sums) to the run on all
    routes - the reference's own run-to-run difference is printed next to it - and a run with every route unrouted
    must leave zeros."""
    a_bits = hidden_bits(M, rng)
    ids_np = np.stack([rng.permutation(E)[:TOPK] for _ in range(M)]).astype(np.int32)
    weights = torch.from_numpy(rng.uniform(0.02, 0.5, (M, TOPK)).astype(np.float32)).to(device)
    x = bf16_tensor(a_bits, device)
    ids = torch.from_numpy(ids_np).to(device)
    P = Planned(prepared, M, device)
    full, again = P.run(x, ids, weights), P.run(x, ids, weights)
    part = rng.choice(3, size=(M, TOPK), p=[0.6, 0.3, 0.1])
    total = torch.zeros_like(full)
    for g in range(3):
        sub = torch.from_numpy(np.where(part == g, ids_np, -1).astype(np.int32)).to(device)
        total.add_(P.run(x, sub, weights, fill=3.0))
    none = P.run(x, torch.full_like(ids, -1), weights, fill=3.0)
    f, t = full.float().flatten(), total.float().flatten()
    cos = float(torch.nn.functional.cosine_similarity(f, t, dim=0))
    rel = float((f - t).norm() / f.norm())
    noise = float((f - again.float().flatten()).norm() / f.norm())
    zeros = bool((none.float() == 0).all())
    empty_rows = int((part != 2).all(axis=1).sum())
    ok = bool(torch.isfinite(t).all()) and cos > 0.999 and zeros
    print(f"    {M} tokens, {M * TOPK} routes on {E} experts: three runs on a 60 / 30 / 10 % split of the routes ({empty_rows} tokens "
          f"without a route in the smallest) add up to the run on all routes: cosine {cos:.6f}, relative difference {rel:.2e} "
          f"(the reference run to run: {noise:.2e}); every route unrouted leaves zeros: {zeros}: {'ok' if ok else 'NOT ok'}", flush=True)
    return ok


class Compact:
    """The compact path at one capacity: the launch and the read-back of its scratch regions."""

    def __init__(self, prepared, ones, M: int, tp: int, fast_math: bool):
        from b12x.moe._shared.kernels import w4a8_compact_micro as CM

        self.CM, self.M, self.ir, self.fast_math = CM, M, K.inter_r(tp), fast_math
        rep = prepared.representation_for("w4a8_mx")
        assert not getattr(rep, "n64_repack", False), "384 / 768 rows take the ordinary prepared layout"
        self.rep, self.ones = rep, ones
        self.one = torch.ones(1, dtype=torch.float32, device=ones.device)
        self.layout = CM._layout(M, TOPK, K.LATENT, self.ir)
        self.scratch = torch.zeros(CM.micro_scratch_nbytes(M, K.LATENT, self.ir, TOPK), dtype=torch.uint8, device=ones.device)

    def run(self, x, ids, weights) -> torch.Tensor:
        route = self.CM.launch_w4a8_compact_micro(
            scratch=self.scratch, a=x, topk_ids=ids, topk_weights=weights, w13=self.rep.w13_rp, w13_scales=self.rep.w13_sfb,
            w2=self.rep.w2_rp, w2_scales=self.rep.w2_sfb, alpha1=self.ones, alpha2=self.ones, input_scale=self.one,
            down_scale=self.one, max_tokens=self.M, num_topk=TOPK, swiglu_limit=None, fast_math=self.fast_math,
            activation="situ")
        torch.cuda.synchronize()
        return route

    def region(self, name: str) -> torch.Tensor:
        off, size = self.layout[name]
        return self.scratch.narrow(0, off, size)

    def dump(self) -> dict:
        """The scratch regions in the CPU kernel's layouts (per pair p = token * 16 + k)."""
        M, ir, P = self.M, self.ir, self.M * TOPK
        n_tiles = (ir + 127) // 128
        n_padded = n_tiles * 128
        inter = self.region("intermediate")
        codes = inter[: P * n_padded].view(P, n_padded)[:, :ir]
        # one packed word of four scale bytes per (N128 tile, pair): [tile][pair][4]
        scales = inter[P * n_padded: P * n_padded + n_tiles * P * 4].view(n_tiles, P, 4).permute(1, 0, 2).reshape(P, n_tiles * 4)
        return dict(a_values=self.region("a_values").view(M, K.LATENT).cpu().numpy().copy(),
                    a_scales=self.region("a_scales").view(M, K.LATENT // 32).cpu().numpy().copy(),
                    proj=bf16_bits(self.region("projections").view(torch.bfloat16).view(P, 2 * ir)).copy(),
                    q=codes.cpu().numpy().copy(), sbytes=scales[:, : ir // 32].cpu().numpy().copy())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--experts", type=int, default=32)
    ap.add_argument("--tokens", default="1,8")
    ap.add_argument("--tp", type=int, default=8)
    ap.add_argument("--fast-math", type=int, default=1)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--skip-dynamic", action="store_true")
    ap.add_argument("--unrouted-tokens", default="24,128", help="token counts of the unrouted-pairs check of the planned path ('' = skip)")
    args = ap.parse_args()
    device = torch.device("cuda", args.device)
    torch.cuda.set_device(device)   # b12x launches on the current device's stream
    fast_math = bool(args.fast_math)
    os.makedirs(os.path.join(args.out, "tables"), exist_ok=True)
    rng = np.random.default_rng(args.seed)
    E = args.experts
    assert E >= TOPK
    records = np.stack([K.random_record(rng, args.tp) for _ in range(E)])
    np.save(os.path.join(args.out, "records.npy"), records)
    print(f"{E} random expert slices (TP{args.tp}: {K.inter_r(args.tp)} rows, record {records.shape[1]:,} B) on "
          f"{torch.cuda.get_device_name(device)}, capability {torch.cuda.get_device_capability(device)}, fast_math {fast_math}", flush=True)
    prepared, ones, logical = prepare(records, args.tp, device)
    ok = True
    for M in [int(x) for x in args.tokens.split(",")]:
        print(f"M = {M}:", flush=True)
        a_bits = hidden_bits(M, rng)
        ids_np = np.stack([rng.permutation(E)[:TOPK] for _ in range(M)]).astype(np.int32)
        w_np = rng.uniform(0.02, 0.5, (M, TOPK)).astype(np.float32)
        x = bf16_tensor(a_bits, device)
        ids = torch.from_numpy(ids_np).to(device)
        weights = torch.from_numpy(w_np).to(device)
        C = Compact(prepared, ones, M, args.tp, fast_math)
        route = C.run(x, ids, weights).clone()
        again = C.run(x, ids, weights)
        same = bool(torch.equal(route.view(torch.int16), again.view(torch.int16)))
        compact_out = route.float().view(M, TOPK, K.LATENT).sum(dim=1).to(torch.bfloat16)
        print(f"    compact path: {M * TOPK} route rows, finite {bool(torch.isfinite(route.float()).all())}, a second run gives the "
              f"same bits: {same}", flush=True)
        ok &= same and bool(torch.isfinite(route.float()).all())
        d = C.dump()
        # a route with id -1: its row is zero, the other rows keep their bits
        ids_hole = ids.clone()
        ids_hole[0, 3] = -1
        hole = C.run(x, ids_hole, weights)
        others = torch.ones(M * TOPK, dtype=torch.bool, device=device)
        others[3] = False
        zero_ok = bool((hole[3].view(torch.int16) == 0).all()) and bool(torch.equal(hole[others].view(torch.int16), route[others].view(torch.int16)))
        print(f"    a route with id -1: a zero row and the other rows unchanged: {zero_ok}", flush=True)
        ok &= zero_ok
        ref = oracle(logical, ones, x, ids, weights, args.tp)
        cos_ref = cosine(compact_out, ref)
        print(f"    compact path vs b12x's float oracle, layer output: cosine {cos_ref:.6f} (b12x's bound for its kernels: "
              f"{ORACLE_COSINE}): {'ok' if cos_ref > ORACLE_COSINE else 'NOT ok'}", flush=True)
        ok &= cos_ref > ORACLE_COSINE
        dyn_bits = np.zeros((M, K.LATENT), dtype=np.uint16)
        if not args.skip_dynamic:
            dyn = Planned(prepared, M, device).run(x, ids, weights)
            a, b = compact_out.float().flatten(), dyn.float().flatten()
            cos, cos_dyn = cosine(compact_out, dyn), cosine(dyn, ref)
            rel = float((a - b).norm() / b.norm())
            print(f"    planned path vs the oracle: cosine {cos_dyn:.6f}: {'ok' if cos_dyn > ORACLE_COSINE else 'NOT ok'}; compact "
                  f"vs planned path: cosine {cos:.6f}, relative difference {rel:.2e}, largest element difference "
                  f"{float((a - b).abs().max()):.4g} at output magnitude {float(b.abs().max()):.4g}", flush=True)
            ok &= cos > 0.999 and cos_dyn > ORACLE_COSINE
            dyn_bits = bf16_bits(dyn)
        np.savez(os.path.join(args.out, f"case_m{M}.npz"), a_bits=a_bits, ids=ids_np, weights=w_np, out=bf16_bits(route),
                 compact_out=bf16_bits(compact_out), dyn_out=dyn_bits, **d)
    from situ_table_probe import probe_tables   # DSL code: imported where FlashInfer and a GPU are present

    gate, up, inv = probe_tables(fast_math, device)
    gate.tofile(os.path.join(args.out, "tables", "k31_situ_gate.f32"))
    up.tofile(os.path.join(args.out, "tables", "k31_situ_up.f32"))
    inv.tofile(os.path.join(args.out, "tables", "b12x_ue8m0_inv.f32"))
    v = (np.arange(65536, dtype=np.uint32) << 16).view(np.float32).astype(np.float64)
    fin = np.isfinite(v) & (np.abs(v) < 80)
    with np.errstate(over="ignore", invalid="ignore"):
        g64 = 4.0 * np.tanh(v / 4.0) / (1.0 + np.exp(-v))
        u64 = 25.0 * np.tanh(v / 25.0)
    eg = np.abs(gate[fin] - g64[fin]) / np.maximum(np.abs(g64[fin]), 1e-30)
    eu = np.abs(up[fin] - u64[fin]) / np.maximum(np.abs(u64[fin]), 1e-30)
    inv_exact = int((inv[1:] == np.ldexp(1.0, 127 - np.arange(1, 256)).astype(np.float32)).sum())
    print(f"tables: gate max relative error against fp64 {eg.max():.2e}, up {eu.max():.2e}; output-scale entries equal to "
          f"2^(127 - byte): {inv_exact} of 255, entry 0 = {inv[0]}", flush=True)
    # last, with the dumps and tables already written: the planned path's handling of unrouted pairs
    unrouted = [int(x) for x in args.unrouted_tokens.split(",") if x]
    if unrouted and not args.skip_dynamic:
        print("planned path with unrouted pairs (id -1):", flush=True)
        for M in unrouted:
            ok &= unrouted_check(prepared, M, E, rng, device)
    print(f"dumps in {args.out}; next: python compare_compact_situ.py --dir {args.out}")
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
