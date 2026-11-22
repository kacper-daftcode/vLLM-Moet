#!/usr/bin/env python3
"""b12x's trellis MoE kernels (FlashInfer as installed) on Kimi-K3.1-Pro's expert geometry: one MoE layer of one
tensor-parallel rank, a prefill fragment of tokens, experts held in a pool of slots that is smaller than the
router's id space - the shape of a prefill that streams missing experts to the cards.

Geometry: hidden 3584, intermediate 3072 / TP (384 at TP8), top-16 of 896 experts, SiTU. Weights are random trellis
payloads in memory (every bit pattern is a valid code; kernel time does not depend on the values), wrapped as an
`exl3-v1` layer extent so that preparation, planning and the launch go through b12x's own entry points.

Two kernel families are driven:

  w4a16   fused W4A16 trellis (fp16 MMA), codebooks lut_e4m3 / mcg, K = 3 or 4. Routes are mapped router id -> slot
          by b12x's route_expert_map; an id mapped to -1 is skipped.
  w4a8    W4A8 trellis (lut_e4m3 decoded to E4M3 in the MMA warps, FP8 MMA), K = 3 or 4. No map in b12x for this
          recipe: ids are rewritten to slots by the caller, -1 for a route that is not on the card.

Per case, on a GPU:
  - time of one layer call on --tokens tokens with every route on the card, and with the given shares of routes on
    the card (the rest skipped): median of --reps bind + run;
  - skipping: the outputs of two calls on complementary halves of the routes add up to the call on all of them, and
    a call with every route skipped returns zeros - what a prefill in passes (resident experts, then streamed
    rounds) relies on.

Without a GPU (--offline): the same manifests, weight plans and launch plans are built and b12x compiles its
launchers for an sm_120 target; nothing is prepared or launched.

    python3 moe_trellis_bench.py [--cases w4a16:lut:3:h,w4a16:lut:4:h,w4a16:mcg:3,w4a16:mcg:4,w4a8:lut:3:h,w4a8:lut:4:h]
        [--tokens 4096] [--slots 512] [--tp 8] [--shares 1.0,0.8,0.5] [--reps 7] [--offline]

Exit 0 = every case ran and its skipping checks hold (offline: every case planned and compiled).
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import traceback

import torch

HID, INTER, TOPK, ROUTER_IDS = 3584, 3072, 16, 896
TILES = (128, 128, 128, 128)      # the 256-wide default of uniform K3 / K4 does not divide 384 rows


def offline_target(sm_count: int = 188, smem: int = 101376) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import multiprocessing

    from b12x._lib import compile_pool

    activity = multiprocessing.get_context("spawn").Array("q", (0, 0))
    compile_pool._initialize_worker(0, (12, 0), "GPU-offline-target", "offline target", sm_count, smem, 102400, activity)


def synthetic_layer(codebook: str, bits: int, hadamard: bool, experts: int, slots: int, seed: int):
    """An exl3-v1 extent of `slots` 32-channel slots with random codes and scale tables, on the host."""
    from b12x.moe._shared.exl3_schema import Exl3Manifest
    from b12x.moe._shared.kernels.w4a16.exl3 import Exl3Layer
    from b12x.moe._shared.kernels.w4a16.exl3_synth import Exl3SynthConfig, _manifest_dict

    config = Exl3SynthConfig(codebook=codebook, num_experts=experts, hidden_size=HID, intermediate_size=INTER,
                             moe_layer_indices=(1,), bits=bits, intermediate_hadamard=hadamard,
                             pre_block=512 if hadamard else None, post_block=128 if hadamard else None,
                             per_expert_input_rotations=False)
    described = _manifest_dict(config)
    described["layers"] = {"1": {"file": "synthetic", "sha256": "0" * 64}}
    manifest = Exl3Manifest.from_dict(described)
    g = torch.Generator(device="cpu").manual_seed(seed)
    payload = experts * 3 * (HID // 16) * 64 * bits
    row = -(-payload // manifest.layout.row_alignment) * manifest.layout.row_alignment
    codes = torch.zeros((slots, row), dtype=torch.uint8)
    codes[:, :payload] = torch.randint(0, 256, (slots, payload), generator=g, dtype=torch.uint8)

    def table(*shape):
        return (torch.rand(shape, generator=g) * 0.5 + 0.75).to(torch.float16)

    return Exl3Layer(manifest=manifest, layer_index=1, first_slot=0, slot_count=slots, codes=codes,
                     rotations=table(slots, experts, 3, 32), gate_suh=table(HID), up_suh=table(HID), down_svh=table(HID),
                     rates_fc1=None, rates_fc2=None,
                     sign_pattern=torch.zeros(experts, dtype=torch.uint8) if hadamard else None)


def weight_plan(recipe: str, codebook: str, bits: int, hadamard: bool, experts: int, n: int):
    from b12x.moe import fused_moe

    kw = dict(quant_modes="w4a16" if recipe == "w4a16" else "w4a8_mx", source_format="exl3", activation="situ",
              params_dtype=torch.bfloat16, num_experts=experts, hidden_size=HID, intermediate_size=n, w13_layout="w31",
              trellis_bits=bits, trellis_tile_config=TILES, trellis_codebook=codebook,
              trellis_rate_granularity="uniform", intermediate_hadamard=hadamard)
    if recipe == "w4a16":
        kw["w4a16_layout"] = "trellis_native"
    if hadamard:
        kw["intermediate_hadamard_blocks"] = (512, 128)
    return fused_moe.plan_weights(**kw)


class Layer:
    """One prepared layer at one token capacity."""

    def __init__(self, recipe: str, wp, prepared, tokens: int, device):
        from b12x.moe import fused_moe

        self.fm, self.recipe, self.prepared, self.tokens, self.device = fused_moe, recipe, prepared, tokens, device
        mode = "w4a16" if recipe == "w4a16" else "w4a8_mx"
        self.plan = fused_moe.plan(fused_moe.Caps(
            max_tokens=tokens, num_topk=TOPK, device=device, weight_plan=wp, core_token_counts=(tokens,),
            route_num_experts=ROUTER_IDS if recipe == "w4a16" else 0, quant_mode=mode,
            apply_router_weight_on_input=False, swiglu_limit=None, swiglu_alpha=None, swiglu_beta=None, frozen=True))
        self.specs = self.plan.scratch_specs()
        self.scratch_bytes = sum(int(torch.empty((), dtype=s.dtype).element_size()) * int(torch.tensor(tuple(s.shape)).prod())
                                 for s in self.specs)
        self.scratch = None
        self.out = None

    def allocate(self) -> None:
        made = tuple(torch.zeros(tuple(int(d) for d in s.shape), dtype=s.dtype, device=self.device) for s in self.specs)
        self.scratch = made[0] if self.recipe == "w4a8" and len(made) == 1 else made
        if self.recipe == "w4a8":
            self.out = torch.zeros((self.tokens, HID), dtype=torch.bfloat16, device=self.device)

    def run(self, x, ids, weights, expert_map=None) -> torch.Tensor:
        """The layer's output (a view of reused storage: clone it to keep it)."""
        if self.recipe == "w4a16":
            binding = self.fm.bind(self.plan, scratch=self.scratch, a=x, experts=self.prepared, topk_weights=weights,
                                   topk_ids=ids, route_expert_map=expert_map)
        else:
            binding = self.fm.bind(self.plan, scratch=self.scratch, a=x, experts=self.prepared, topk_weights=weights,
                                   topk_ids=ids, output=self.out, input_scales_static=True, unit_scale_contract=False)
        result = self.fm.run(binding=binding)
        torch.cuda.synchronize()
        return self.out if self.recipe == "w4a8" else result


def routes(tokens: int, slots: int, share: float, seed: int, device):
    """Router ids [tokens, 16] int32, distinct within a token: per route, a resident id (below `slots`) with
    probability `share`, an id that is not on the card otherwise; and softmax weights."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    resident = torch.rand((tokens, slots), generator=g).argsort(dim=1)[:, :TOPK]
    absent = slots + torch.rand((tokens, ROUTER_IDS - slots), generator=g).argsort(dim=1)[:, :TOPK]
    take = torch.rand((tokens, TOPK), generator=g) < share
    ids = torch.where(take, resident, absent).to(torch.int32)
    weights = torch.softmax(torch.randn((tokens, TOPK), generator=g), dim=-1).float()
    return ids.to(device), weights.to(device)


def median_ms(fn, reps: int) -> float:
    fn()
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return sorted(times)[len(times) // 2] * 1e3


def run_case(case: str, args, device) -> bool:
    parts = case.split(":")
    recipe, codebook, bits, hadamard = parts[0], {"lut": "lut_e4m3", "mcg": "mcg"}[parts[1]], int(parts[2]), "h" in parts[3:]
    n, slots, T = INTER // args.tp, args.slots, args.tokens
    name = f"{recipe} {codebook} K{bits}{' +intermediate-Hadamard' if hadamard else ''}, N {n}, {slots} slots"
    t0 = time.time()
    layer = synthetic_layer(codebook, bits, hadamard, slots, n // 32, seed=bits * 31 + len(case))
    wp = weight_plan(recipe, codebook, bits, hadamard, slots, n)
    from b12x.moe import fused_moe
    from b12x.moe.checkpoints.exl3 import trellis_from_exl3

    source, weights = trellis_from_exl3(layer)        # the adapter's own validation of the extent, on the host
    payload_mib = weights.codes.numel() / 2**20
    L = Layer(recipe, wp, None, T, device)
    launch = L.plan.launch_plan
    print(f"[{name}] planned for {T} tokens: implementation {launch.implementation!r}, scratch {L.scratch_bytes / 2**20:,.0f} MiB, "
          f"payload {payload_mib:,.0f} MiB ({payload_mib / slots:.3f} MiB per expert), uniform bits {source.uniform_bits}; "
          f"{time.time() - t0:.1f} s", flush=True)
    if args.offline:
        return True

    t0 = time.time()
    L.prepared = fused_moe.prepare_weights(plan=wp, params_dtype=torch.bfloat16, exl3_layer=layer, exl3_device=device)
    L.allocate()
    torch.cuda.synchronize()
    print(f"[{name}] prepared on the card in {time.time() - t0:.1f} s; memory allocated {torch.cuda.memory_allocated() / 2**30:.2f} GiB",
          flush=True)
    g = torch.Generator(device="cpu").manual_seed(99)
    x = (torch.randn((T, HID), generator=g) * 1e-2).to(torch.bfloat16).to(device)
    identity = torch.full((ROUTER_IDS,), -1, dtype=torch.int32, device=device)
    identity[:slots] = torch.arange(slots, dtype=torch.int32, device=device)

    def call(ids, w, emap=identity):
        if recipe == "w4a16":
            return L.run(x, ids, w, emap)
        local = torch.where(ids < slots, ids, torch.full_like(ids, -1))       # the caller's mapping: id -> slot or -1
        if emap is not identity:
            local = torch.where(emap[ids.long().clamp_min(0)] >= 0, local, torch.full_like(local, -1))
        return L.run(x, local, w)

    ok = True
    for share in [float(s) for s in args.shares.split(",")]:
        ids, w = routes(T, slots, share, seed=int(share * 1000) + 7, device=device)
        on_card = int((ids < slots).sum())
        ms = median_ms(lambda: call(ids, w), args.reps)
        out = call(ids, w).float()
        finite = bool(torch.isfinite(out).all())
        ok &= finite
        print(f"[{name}] {T} tokens, {on_card} of {T * TOPK} routes on the card ({100 * on_card / (T * TOPK):.0f} %): "
              f"{ms:8.2f} ms per layer call = {on_card / ms / 1e3:7.2f} M routes/s; finite {finite}, "
              f"non-zero {int(torch.count_nonzero(out)) > 0}", flush=True)

    # skipping: complementary halves of the slots add up; everything skipped is zero
    ids, w = routes(T, slots, 1.0, seed=5, device=device)
    full = call(ids, w).float().clone()
    again = call(ids, w).float().clone()
    half_a, half_b = identity.clone(), identity.clone()
    half_a[slots // 2:] = -1
    half_b[:slots // 2] = -1
    total = call(ids, w, half_a).float().clone() + call(ids, w, half_b).float().clone()
    none = call(ids, w, torch.full_like(identity, -1)).float().clone()
    cos = float(torch.nn.functional.cosine_similarity(full.flatten(), total.flatten(), dim=0))
    rel = float((full - total).norm() / full.norm().clamp_min(1e-30))
    noise = float((full - again).norm() / full.norm().clamp_min(1e-30))
    zeros = bool((none == 0).all())
    good = cos > 0.999 and zeros and bool(torch.isfinite(total).all())
    ok &= good
    print(f"[{name}] skipping: two calls on complementary halves of the slots add up to the call on all routes: cosine {cos:.6f}, "
          f"relative difference {rel:.2e} (the same call twice: {noise:.2e}); every route skipped gives zeros: {zeros}: "
          f"{'ok' if good else 'NOT ok'}", flush=True)
    del L, layer, weights
    torch.cuda.empty_cache()
    return ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default="w4a16:lut:3:h,w4a16:lut:4:h,w4a16:mcg:3,w4a16:mcg:4,w4a8:lut:3:h,w4a8:lut:4:h")
    ap.add_argument("--tokens", type=int, default=4096)
    ap.add_argument("--slots", type=int, default=512)
    ap.add_argument("--tp", type=int, default=8)
    ap.add_argument("--shares", default="1.0,0.8,0.5")
    ap.add_argument("--reps", type=int, default=7)
    ap.add_argument("--offline", action="store_true")
    args = ap.parse_args()
    if args.offline:
        offline_target()
    import importlib.metadata as md

    device = torch.device("cuda", 0)
    print(f"flashinfer-python {md.version('flashinfer-python')}, torch {torch.__version__}; "
          + ("offline target sm_120 (nothing is launched)" if args.offline else f"card {torch.cuda.get_device_name(0)}"), flush=True)
    results = {}
    for case in [c for c in args.cases.split(",") if c]:
        try:
            results[case] = run_case(case, args, device)
        except BaseException as ex:  # noqa: BLE001 - one case's failure must not cost the others
            results[case] = False
            print(f"[{case}] FAILED: {type(ex).__name__}: {' '.join(str(ex).split())[:600]}", flush=True)
            traceback.print_exc()
            if not args.offline:
                torch.cuda.empty_cache()
    print("cases: " + ", ".join(f"{c} {'ok' if v else 'FAILED'}" for c, v in results.items()), flush=True)
    good = all(results.values())
    print("PASS" if good else "FAIL")
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
