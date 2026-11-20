"""The hybrid's load-time path through vLLM's own patched methods and b12x's own weight preparation, without a GPU.

test_runtime_host.py plays vLLM's side with its own copy of the patched call sequence and a made-up weight layout.
Here the methods are vLLM's, as patch_vllm_k31_cpu_tier.py leaves them in the serving image, and the preparation is
b12x's (it has a host path for these geometries):

    Mxfp4MoEMethod.create_weights            the parameters of a routed-expert layer (the tier's hook)
    make_mxfp4_moe_quant_config, B12xExperts vLLM's quantization config and experts object for the b12x backend
    B12xExperts.process_weights_after_loading   the tier's hook (records, resident rows), b12x's preparation, the
                                             release of the source parameters

and then, on what they leave behind, the runtime's own steps of the first decode call that need no GPU kernel:
the tier (cpu_tier_gpu.CpuTier on the extension built for the host), the pools attached to b12x's prepared
storages, promotions through the placement manager and the prefill's scratch pool. Checked byte for byte against
the gather of each expert's record through b12x_layout.py's tables (which b12x_layout_probe.py holds to b12x's
preparation): every resident slot after the load, the promoted experts' slots and slot-table entries, the scratch
pool's slots - in the runtime's dummy mode (every expert loaded, records dumped from the loaded weights: the first
boot's mode), with a store (the parameters hold the slots only, the loader fills the resident ones) and with a
store that fills the resident slots too (the loader sees one expert per layer). The store's records keep the FP4
-0 codes a checkpoint has; vLLM clears them before b12x, and so must a promotion.

Not covered: vLLM's model construction and loader around these methods (the layer here is a bare module with the
attributes the methods read; the methods are called in vLLM's order), every GPU kernel, streams and CUDA graphs.

    python3 test_vllm_load_host.py --scratch <dir> [--tp 8] [--cases dummy,store,store-residents] [--cpus 2-7]
        [--dispatcher-cpu 1] [--main-cpu 0]

Needs the serving image with patch_vllm_k31_cpu_tier.py applied (a container without a GPU will do).
"""
from __future__ import annotations

import argparse
import contextlib
import os
import subprocess
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_HERE, "..", "cpu_moe"))

E, RESIDENT, SPARE, SCRATCH, MODEL_LAYERS = 40, 20, 4, 16, (1, 2)
PREFIX = "VLLM_MOET_K31_CPU_TIER"


def child(args) -> int:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch

    import b12x_layout as BL
    import k31_mxfp4 as K
    from test_cpu_moe_k31 import parse_cpus

    case, tp = args.child, args.tp
    ir, HID, REC = K.inter_r(tp), K.LATENT, K.record_bytes(tp)
    tab = BL.tables(tp)
    tables = os.path.join(args.scratch, "tables")
    BL.save(tab, tables, tp, origin="formulas")
    rng = np.random.default_rng(23)
    # records with -0 codes left in, as a checkpoint has them: [model layer][expert]
    records = {}
    for ml in MODEL_LAYERS:
        recs = np.stack([K.random_record(rng, tp) for _ in range(E)])
        raw = rng.integers(0, 256, recs.shape, dtype=np.uint8)
        for e in range(E):
            p, q = K.split_record(recs[e], tp), K.split_record(raw[e], tp)
            for k in ("w1n", "w3n", "w2n"):
                p[k][...] = q[k]
        records[ml] = recs
    env = {"": "1", "RESIDENT": str(RESIDENT), "SPARE": str(SPARE), "SCRATCH": str(SCRATCH), "TABLES": tables, "PIN": "0",
           "MAX_PROMOTIONS": "4", "PROMOTE_WINDOW": "0", "TARGET_LAYERS": "93", "LOG": "1", "TIMEOUT_MS": "2000",
           "RANK_CPUS": ",".join(str(c) for c in parse_cpus(args.cpus)), "RANK_DISPATCHERS": str(args.dispatcher_cpu),
           "RANK_MAIN_CPUS": str(args.main_cpu)}
    if case != "dummy":
        store_dir = os.path.join(args.scratch, "store")
        os.makedirs(os.path.join(store_dir, "rank0"), exist_ok=True)
        for ml in MODEL_LAYERS:
            records[ml].tofile(os.path.join(store_dir, "rank0", f"layer{ml:02d}.bin"))
        env["STORE"] = store_dir
    if case == "store-residents":
        env.update(STORE_RESIDENTS="1", STORE_MODE="all")
    for k, v in env.items():
        os.environ[PREFIX + ("_" + k if k else "")] = v

    torch.set_num_threads(1)
    dev = torch.device("cpu")

    # ---- vLLM's own objects ------------------------------------------------------------------------------------------
    import vllm.model_executor.layers.fused_moe.b12x as vb
    import vllm.model_executor.layers.quantization.mxfp4 as vq
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig, FusedMoEParallelConfig, RoutingMethodType
    from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import Mxfp4MoeBackend, make_mxfp4_moe_quant_config

    import vllm_moet_k31_cpu_tier as RT

    # torch.cuda's streams and events: no-ops (as in test_runtime_host.py; their order is not tested). After vLLM's
    # imports, which use the real classes in annotations.
    class _Stream:
        def __init__(self, device=None): pass
        def wait_event(self, ev): pass
        def wait_stream(self, s): pass
        def synchronize(self): pass

    class _Event:
        def __init__(self, enable_timing=False): self.t = 0.0
        def record(self, stream=None): self.t = time.perf_counter()
        def query(self): return True
        def synchronize(self): pass
        def elapsed_time(self, other): return (other.t - self.t) * 1e3

    main_stream = _Stream()
    torch.cuda.Stream = _Stream
    torch.cuda.Event = _Event
    torch.cuda.current_stream = lambda device=None: main_stream
    torch.cuda.stream = contextlib.contextmanager(lambda s: (yield))
    torch.cuda.synchronize = lambda *a, **k: None
    torch.cuda.is_current_stream_capturing = lambda: False

    patched = {name: getattr(mod, "_moet_k31", None) is RT for name, mod in (("b12x.py", vb), ("mxfp4.py", vq))}
    if not all(patched.values()):
        print(f"{case}: vLLM is not patched in this environment ({patched}): run patch_vllm_k31_cpu_tier.py first\nFAIL")
        return 1
    assert RT.ENABLED and RT.SPARE == SPARE and RT.SCRATCH_SLOTS == SCRATCH

    def moe_config() -> FusedMoEConfig:
        par = FusedMoEParallelConfig(tp_size=tp, pcp_size=1, dp_size=1, ep_size=1, tp_rank=0, pcp_rank=0, dp_rank=0, ep_rank=0,
                                     sp_size=1, use_ep=False, all2all_backend="", enable_eplb=False)
        return FusedMoEConfig(num_experts=E, experts_per_token=K.TOPK, hidden_dim=HID, intermediate_size=K.INTER,
                              num_local_experts=E, num_logical_experts=E, activation=MoEActivation.SITU, device=dev,
                              routing_method=RoutingMethodType.TopK, moe_parallel_config=par, in_dtype=torch.bfloat16,
                              moe_backend="b12x", activation_situ_beta=4.0, activation_situ_linear_beta=25.0)

    class Layer(torch.nn.Module):   # what the methods below read of vLLM's RoutedExperts
        def __init__(self, ml: int):
            super().__init__()
            self.layer_name = f"language_model.model.layers.{ml}.block_sparse_moe.experts"
            self.ml, self.global_num_experts = ml, E
            self.activation, self.apply_router_weight_on_input = MoEActivation.SITU, False

    def logical(rec: np.ndarray):
        p = K.split_record(rec, tp)
        return (np.concatenate([p["w1n"], p["w3n"]], axis=0), np.concatenate([p["w1s"], p["w3s"]], axis=0), p["w2n"], p["w2s"])

    def canonical(rec: np.ndarray) -> np.ndarray:
        """The record with its -0 codes as +0: what vLLM hands to b12x, and what a promotion repacks."""
        out = rec.copy()
        p = K.split_record(out, tp)
        for k in ("w1n", "w3n", "w2n"):
            mag = p[k] & 0x77
            nonzero = (mag | (mag >> 1) | (mag >> 2)) & 0x11
            p[k][...] = p[k] & (0x77 | (nonzero << 3))
        return out

    def expected(rec: np.ndarray) -> dict:
        """b12x's prepared storages of one expert: the gather of the canonical record through the layout tables."""
        w13, w13s, w2, w2s = logical(canonical(rec))
        return BL.gather(tab, w13.reshape(-1), w13s.reshape(-1), w2.reshape(-1), w2s.reshape(-1))

    def slot_bytes(pool: dict, s: int) -> dict:
        return {name: pool[name][s].contiguous().view(torch.uint8).reshape(-1).numpy() for name in BL.NAMES}

    def differs(pool: dict, s: int, rec: np.ndarray) -> int:
        got, want = slot_bytes(pool, s), expected(rec)
        return sum(int((got[name] != want[name]).sum()) for name in BL.NAMES)

    # vLLM's order: the model is constructed (every layer's parameters), then the checkpoint is loaded, then every
    # layer's weights are processed
    layers, methods, impls = [], [], []
    for ml in MODEL_LAYERS:
        layer = Layer(ml)
        method = object.__new__(vq.Mxfp4MoEMethod)   # its constructor asks the oracle, which asks the GPU
        method.moe = moe_config()
        vq.Mxfp4MoEMethod.create_weights(method, layer, E, HID, ir, torch.bfloat16, weight_loader=lambda *a, **k: None)
        layers.append(layer)
        methods.append(method)
    rows = int(layers[0].w13_weight.shape[0])
    for layer in layers:
        assert int(layer.w13_weight.shape[0]) == rows == (E if case == "dummy" else RESIDENT + SPARE), layer.w13_weight.shape
        assert tuple(layer.w13_weight.shape[1:]) == (2 * ir, HID // 2) and tuple(layer.w2_weight_scale.shape[1:]) == (HID, ir // 32)
        for e in range(E):   # the loader: an expert goes to its local row, or nowhere
            s = e if case == "dummy" else layer._map_global_expert_id_to_local_expert_id(e)
            if s < 0 or (case == "store-residents" and e != 0):   # there: a checkpoint that keeps one expert per layer
                continue
            w13, w13s, w2, w2s = logical(records[layer.ml][e])
            layer.w13_weight.data[s] = torch.from_numpy(w13.copy())
            layer.w13_weight_scale.data[s] = torch.from_numpy(w13s.copy())
            layer.w2_weight.data[s] = torch.from_numpy(w2.copy())
            layer.w2_weight_scale.data[s] = torch.from_numpy(w2s.copy())
    for layer, method in zip(layers, methods):
        quant = make_mxfp4_moe_quant_config(mxfp4_backend=Mxfp4MoeBackend.B12X_MXFP4_MXFP8, w1_scale=layer.w13_weight_scale,
                                            w2_scale=layer.w2_weight_scale, layer=layer)
        impl = vb.B12xExperts(method.moe, quant)
        impl.process_weights_after_loading(layer)
        impls.append(impl)
    S = RT.S
    ok = len(S.pools) == len(layers) and S.tp == tp
    # b12x prepares these weights in the storage it is handed; vLLM then drops the layer's source parameters
    discards = [bool(i._prepared().plan.discards_source_parameters) for i in impls]
    released = [int(layer.w13_weight.numel()) == 0 and int(layer.w13_weight_scale.numel()) == 0 for layer in layers]
    quant_mode = impls[0]._quant_mode
    print(f"{case}: vLLM's create_weights gave {rows} expert rows; B12xExperts (quant mode {quant_mode}) prepared "
          f"{[int(i._prepared().num_experts) for i in impls]} slots; the plan discards the source parameters: {discards}, "
          f"released by vLLM: {released}", flush=True)
    ok &= quant_mode == "w4a8_mx" and released == discards and all(int(i._prepared().num_experts) == RESIDENT + SPARE for i in impls)

    # ---- the runtime's first decode call, as far as it goes without a GPU kernel -----------------------------------
    RT._create_tier_if_needed(dev)
    for li, impl in enumerate(impls):
        RT._attach(impl, li)
    bad_res = n_res = 0
    for li, layer in enumerate(layers):
        P = S.pools[li]
        table = P.slot_table.numpy()
        for s, e in enumerate(S.layers[li].residents):
            n_res += 1
            bad_res += int(table[e] != s) + int(differs(P.pool, s, records[layer.ml][e]) > 0)
        ok &= int((table >= 0).sum()) == RESIDENT and np.array_equal(table, P.slot_of_expert)
    print(f"{case}: {n_res} resident slots of {len(layers)} layers against the gather of their experts' records: {bad_res} "
          f"wrong (slot-table entry or prepared bytes)", flush=True)
    ok &= bad_res == 0 and n_res == RESIDENT * len(layers)

    # promotions: misses of experts that are not resident, through the placement manager, in two steps (the second
    # one evicts: the spare slots are full after the first)
    bad_pro = n_pro = evicted = 0
    for step, (li, picks) in enumerate(((0, (21, 25, 30, 33)), (1, (22, 39)), (0, (27, 35, 38)))):
        P = S.pools[li]
        before = P.slot_of_expert.copy()
        S.manager.before_launch()
        misses = np.array([[step + 1, li, e, 1] for e in picks], dtype=np.int32)
        n = S.manager.after_launch(misses)
        table = P.slot_table.numpy()
        for e in picks:
            s = int(table[e])
            n_pro += 1
            bad_pro += int(s < 0) or int(differs(P.pool, s, records[layers[li].ml][e]) > 0)
        gone = [int(e) for e in np.nonzero((before >= 0) & (table < 0))[0]]
        evicted += len(gone)
        ok &= n == len(picks) and np.array_equal(table, P.slot_of_expert) and len(set(table[table >= 0].tolist())) == int((table >= 0).sum())
    S.manager.before_launch()
    print(f"{case}: {n_pro} promotions through the placement manager into b12x's prepared storages: {bad_pro} wrong; "
          f"{evicted} experts evicted for them; {S.manager.stats}", flush=True)
    ok &= bad_pro == 0 and evicted > 0

    # the prefill's scratch pool: b12x prepares it from zeros; records staged and repacked into its slots
    sc = RT._scratch_pool(impls[0], 0, dev)
    picks = [37, 29, 21, 39, 31, 24, 20, 36]   # not static residents: a store without the residents has no record of those
    if case != "store":
        picks += [3, 0, 12]
    ptrs = [RT._record_ptr(0, e) for e in picks]
    assert all(ptrs), "an expert without a record in DRAM"
    RT._stage_and_repack(sc, ptrs)
    bad_sc = sum(int(differs(sc.pool, i, records[layers[0].ml][e]) > 0) for i, e in enumerate(picks))
    untouched = sum(int(slot_bytes(sc.pool, i)[name].any()) for i in range(len(picks), SCRATCH) for name in BL.NAMES)
    print(f"{case}: scratch pool of {sc.n} slots prepared by b12x through vLLM's _prepare_experts: {len(picks)} records staged and "
          f"repacked, {bad_sc} wrong; bytes set in the other slots: {untouched}", flush=True)
    ok &= bad_sc == 0 and untouched == 0 and sc.n == SCRATCH
    err = S.tier.error()
    print(f"{case}: error word {err}: {'PASS' if ok and err == 0 else 'FAIL'}", flush=True)
    return 0 if ok and err == 0 else 1   # the runtime's exit hook stops and closes the tier


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scratch", required=True, help="a directory on a real filesystem (the tables, the store's files)")
    ap.add_argument("--tp", type=int, default=8)
    ap.add_argument("--cases", default="dummy,store,store-residents")
    ap.add_argument("--cpus", default="2-7")
    ap.add_argument("--dispatcher-cpu", type=int, default=1)
    ap.add_argument("--main-cpu", type=int, default=0)
    ap.add_argument("--child", default="", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.child:
        os.sched_setaffinity(0, {args.main_cpu})
        return child(args)
    failed = []
    for case in args.cases.split(","):   # one process per case: the runtime reads its environment at import
        scratch = os.path.join(args.scratch, f"{case}-tp{args.tp}")
        os.makedirs(scratch, exist_ok=True)
        cmd = [sys.executable, "-B", os.path.abspath(__file__), "--scratch", scratch, "--tp", str(args.tp), "--cpus", args.cpus,
               "--dispatcher-cpu", str(args.dispatcher_cpu), "--main-cpu", str(args.main_cpu), "--child", case]
        if subprocess.run(cmd).returncode != 0:
            failed.append(case)
    print("PASS" if not failed else f"FAIL ({', '.join(failed)})")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
