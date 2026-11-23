"""The hybrid's vLLM runtime (vllm_moet_k31_cpu_tier.py + placement_manager.py) end to end without a GPU and without
vLLM: its Python runs for real - registration, the records, slot tables, the decode call's quant / publish / launch /
inject / sum sequence, the placement manager's promotions, the streamed prefill, the debug references - against the
real host tier (dispatcher, kernel pool, store), while everything the GPU would do is played on the host:

  - b12x's compact launch, rows quant and top-k sum, vLLM's planned run, b12x's weight preparation: stand-ins with
    the real functions' signatures that compute with the CPU expert kernel (the launch on the records it recovers
    from the "prepared" storages through a made-up, non-trivial weight layout);
  - the extension's kernels (publish, wait + inject, repack, promotions, staging), one of
      --ext host    (default) cpu_tier_cuda.cu itself, built for the host (cuda_host_emu.py), under the real
                    cpu_tier_gpu.CpuTier: the kernels' logic, their argument checks and the mailboxes they share
                    with the dispatcher are the real ones (needs a C++20 compiler and ninja, as the GPU build does);
      --ext python  Python with the kernels' rules on cpu_tier.HostTier, with checks of its own (the tables a
                    repack is handed, null record pointers);
  - torch.cuda's streams and events: no-ops (the order of streams is NOT tested here).

So this checks the runtime's bookkeeping and plumbing - which record, token, weight, row and slot goes where, in
every mode - and nothing about the GPU kernels' arithmetic or the stream ordering. Needs torch (CPU is enough).

    python test_runtime_host.py --scratch <dir> [--cpus 2-7] [--dispatcher-cpu 1] [--main-cpu 0] [--steps 60]
                                [--cases dummy,store,store-residents,store-tail] [--ext host|python]

Per case (its own process: the runtime reads its environment at import), with 72 experts in 3 layers, 14 resident
+ 6 spare slots: every layer output of every decode step (1 and 2 tokens) == the all-resident reference bit for bit
while promotions move experts through the slots; the slot tables equal the mirrors; the runtime's own
DEBUG_COMPACT check (on every sixth step) counts no mismatch; calls of 24 tokens (the streamed prefill: more missing
experts than the scratch pool's 32 slots) == the resident run plus the streamed rounds, added in the runtime's
order, bit for bit; the runner hook raises once the tier has failed closed.

The cases: dummy (every expert loaded, the records dumped from the loaded weights), store (R-slot parameters, the
loader fills the resident slots, the records from the store's files), store-residents (the resident slots from the
store too: the loader sees one expert per layer), store-tail (as before with 40 records per layer in DRAM, the rest
read through io_uring - docker needs a seccomp profile that allows it).
"""
from __future__ import annotations

import argparse
import contextlib
import ctypes
import json
import os
import subprocess
import sys
import time
import types

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_HERE, "..", "cpu_moe"))

E, L_MODEL, RESIDENT, SPARE, SCRATCH = 72, (1, 2, 3), 14, 6, 32
HID, TOPK, TP = 3584, 16, 8
DEBUG_EVERY = 6
PREFIX = "VLLM_MOET_K31_CPU_TIER"


# ---------------------------------------------------------------------------------------------------------------
# the made-up prepared layout: a fixed permutation of a slot's nibbles / scale bytes (what the layout probe measures
# on a GPU), applied by the stand-in for b12x's preparation and by the stand-ins for the repack kernels
# ---------------------------------------------------------------------------------------------------------------
def nibbles(b: np.ndarray) -> np.ndarray:
    return np.stack((b & 0xF, b >> 4), axis=-1).reshape(-1)


def pack(nib: np.ndarray) -> np.ndarray:
    return (nib[0::2] | (nib[1::2] << 4)).astype(np.uint8)


class Layout:
    def __init__(self, ir: int):
        self.ir = ir
        self.n = dict(w13=2 * ir * HID, w13s=2 * ir * (HID // 32), w2=HID * ir, w2s=HID * (ir // 32))   # nibbles / bytes per slot
        # a permutation per storage that is cheap to gather (runs of 64 reversed, the whole rotated by an odd offset)
        # and different for each of the four
        self.idx = {k: np.roll(np.arange(v, dtype=np.int32).reshape(-1, 64)[:, ::-1].reshape(-1), 12345 + 2 * i)
                    for i, (k, v) in enumerate(self.n.items())}
        self.inv = {k: np.argsort(v).astype(np.int32) for k, v in self.idx.items()}

    def save(self, tables_dir: str) -> None:
        os.makedirs(tables_dir, exist_ok=True)
        for k, v in self.idx.items():
            np.save(os.path.join(tables_dir, f"b12x_layout_{k}.npy"), v)

    def logical(self, rec: np.ndarray):
        """A record -> the four logical arrays the preparation sees: [w1; w3] nibble bytes, [w1s; w3s], w2, w2s."""
        import k31_mxfp4 as K
        p = K.split_record(rec, TP)
        return (np.concatenate([p["w1n"].reshape(-1), p["w3n"].reshape(-1)]), np.concatenate([p["w1s"].reshape(-1), p["w3s"].reshape(-1)]),
                p["w2n"].reshape(-1), p["w2s"].reshape(-1))

    def prepare(self, n13, s13, n2, s2):
        """Logical arrays of one slot -> its prepared rows (the gather the repack kernel does)."""
        return (pack(nibbles(n13)[self.idx["w13"]]), s13[self.idx["w13s"]], pack(nibbles(n2)[self.idx["w2"]]), s2[self.idx["w2s"]])

    def record(self, w13, w13s, w2, w2s) -> np.ndarray:
        """Prepared rows of one slot -> the record they came from."""
        ir = self.ir
        n13 = pack(nibbles(w13)[self.inv["w13"]])
        s13 = w13s[self.inv["w13s"]]
        n2 = pack(nibbles(w2)[self.inv["w2"]])
        s2 = w2s[self.inv["w2s"]]
        h, hs = ir * (HID // 2), ir * (HID // 32)
        return np.concatenate([n13[:h], s13[:hs], n13[h:], s13[hs:], n2, s2])


def canonicalize(a: np.ndarray) -> np.ndarray:
    """-0 codes -> +0 (vLLM does it before b12x prepares the weights)."""
    mag = a & 0x77
    nonzero = (mag | (mag >> 1) | (mag >> 2)) & 0x11
    return a & (0x77 | (nonzero << 3))


def child(args) -> int:
    import torch

    import k31_b12x as B
    import k31_mxfp4 as K
    from cpu_tier import HostTier, host_lib
    from test_cpu_moe_k31 import hidden, parse_cpus

    import hashlib

    case = args.child
    cpus = parse_cpus(args.cpus)
    assert len(cpus) >= 2, "--cpus: at least two (the last one runs the stand-in for the GPU's expert kernels)"
    tier_cpus, ref_cpu = cpus[:-1], cpus[-1]
    ir = K.inter_r(TP)
    H = host_lib(TP)
    REC = H.RECORD_BYTES
    lay = Layout(ir)
    tables = os.path.join(args.scratch, "tables")
    lay.save(tables)
    rng = np.random.default_rng(17)
    # records with -0 codes left in (the checkpoint has them): [layer][expert]
    records = {}
    for ml in L_MODEL:
        recs = np.stack([K.random_record(rng, TP) for _ in range(E)])
        raw = rng.integers(0, 256, recs.shape, dtype=np.uint8)
        for e in range(E):
            p, q = K.split_record(recs[e], TP), K.split_record(raw[e], TP)
            for k in ("w1n", "w3n", "w2n"):
                p[k][...] = q[k]
        records[ml] = recs
    store_dir = os.path.join(args.scratch, "store")
    if case != "dummy":
        os.makedirs(os.path.join(store_dir, "rank0"), exist_ok=True)
        for ml in L_MODEL:
            records[ml].tofile(os.path.join(store_dir, "rank0", f"layer{ml:02d}.bin"))
    placement = os.path.join(args.scratch, "placement.json")
    residents = {ml: sorted(int(e) for e in np.random.default_rng(100 + ml).permutation(E)[:RESIDENT]) for ml in L_MODEL}
    with open(placement, "w") as f:
        json.dump(dict(layers={str(ml): dict(resident=residents[ml]) for ml in L_MODEL}), f)

    env = {"": "1", "PLACEMENT": placement, "SPARE": str(SPARE), "TABLES": tables, "SCRATCH": str(SCRATCH), "MAX_PROMOTIONS": "4",
           "PROMOTE_WINDOW": "3", "PIN": "0", "RANK_CPUS": ",".join(str(c) for c in tier_cpus),
           "RANK_DISPATCHERS": str(args.dispatcher_cpu), "RANK_MAIN_CPUS": str(args.main_cpu), "LOG": "1", "LOG_EVERY": "40",
           "DEBUG": "1", "TIMEOUT_MS": "20000"}
    if case != "dummy":
        env["STORE"] = store_dir
    if case in ("store-residents", "store-tail"):
        env["STORE_RESIDENTS"] = "1"
        env["STORE_MODE"] = "all"
    if case == "store-tail":
        # 40 of a layer's 72 records in DRAM: the runtime's compact check pins up to 32 of one layer at once
        env.update(STORE_NVME="1", STORE_DRAM_RECORDS="40", STORE_NVME_QD="4")
    for k, v in env.items():
        os.environ[PREFIX + ("_" + k if k else "")] = v

    # ---- torch.cuda: no-ops ---------------------------------------------------------------------------------
    class _Stream:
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
    torch.cuda.Stream = lambda device=None: _Stream()
    torch.cuda.Event = _Event
    torch.cuda.current_stream = lambda device=None: main_stream
    torch.cuda.stream = contextlib.contextmanager(lambda s: (yield))
    torch.cuda.synchronize = lambda *a, **k: None
    torch.cuda.is_current_stream_capturing = lambda: False
    torch.set_num_threads(1)   # this process sits on one core: torch's own pool would only fight over it
    dev = torch.device("cpu")

    # ---- the kernel on the host: the stand-in for every GPU expert computation -------------------------------------
    ref_pool = B.Pool(H.kernel, [ref_cpu])

    def expert_rows(recs: list, tokens: list, weights: list, aq: np.ndarray, as_: np.ndarray) -> np.ndarray:
        """bf16 bits [P, HID]: pair p = (record recs[p], token tokens[p], weight weights[p])."""
        P = len(recs)
        out = np.zeros((max(P, 1), HID), dtype=np.uint16)
        if P:
            keep = [np.ascontiguousarray(r) for r in recs]
            plan = ref_pool.plan([int(r.ctypes.data) for r in keep], [1] * P, [int(t) for t in tokens], [float(w) for w in weights],
                                 list(range(P)))
            ref_pool.run(plan, np.ascontiguousarray(aq), np.ascontiguousarray(as_), out)
        return out[:P]

    def bits_of(t: "torch.Tensor") -> np.ndarray:
        return t.contiguous().view(torch.int16).numpy().view(np.uint16)

    def sum_rows(rows_bits: np.ndarray, ids: np.ndarray, T: int) -> np.ndarray:
        """The top-k sum: a token's rows of the routes with id >= 0, added in route order in fp32, rounded to bf16."""
        rows = torch.from_numpy(rows_bits.view(np.int16).copy()).view(torch.bfloat16).float().view(T, TOPK, HID)
        acc = torch.zeros(T, HID, dtype=torch.float32)
        for k in range(TOPK):
            acc += torch.where(torch.from_numpy(ids.reshape(T, TOPK)[:, k:k + 1] >= 0), rows[:, k], torch.zeros(()))
        return bits_of(acc.to(torch.bfloat16))

    # ---- the stand-in for a set of prepared slots, and the record of a slot ---------------------------------------
    recovered: dict = {}   # fingerprint of a slot's prepared bytes -> its record (whoever wrote the slot, however)

    def slot_record(w13, w13s, w2, w2s, s: int, rows: int) -> np.ndarray:
        v = [t.contiguous().view(torch.uint8).view(rows, -1)[s].numpy() for t in (w13, w13s, w2, w2s)]
        h = hashlib.blake2b(digest_size=16)
        h.update(v[1].tobytes())
        for a in (v[0], v[2], v[3]):
            h.update(a[:4096].tobytes())
        key = h.digest()
        rec = recovered.get(key)
        if rec is None:
            rec = recovered[key] = lay.record(*v)
        return rec

    # ---- b12x: the compact launch, the rows quant, the top-k sum (the real functions' signatures) ------------------
    def _layout(max_tokens: int, num_topk: int, k: int, n: int) -> dict:
        cap, rows = int(max_tokens), int(max_tokens) * int(num_topk)
        n_tiles = (n + 127) // 128
        regions = (("a_values", cap * k), ("a_scales", cap * (k // 32)), ("a_mma_scales", ((cap + 127) // 128) * ((k + 127) // 128) * 512),
                   ("projections", rows * 2 * n * 2), ("intermediate", rows * n_tiles * 128 + rows * n_tiles * 4), ("route_output", rows * k * 2))
        offset, result = 0, {}
        for name, size in regions:
            offset = (offset + 255) // 256 * 256
            result[name] = (offset, int(size))
            offset += int(size)
        result["total"] = (0, (offset + 255) // 256 * 256)
        return result

    def micro_scratch_nbytes(max_tokens: int, k: int, n: int, num_topk: int) -> int:
        return _layout(max_tokens, num_topk, k, n)["total"][1]

    def quantize_mxfp8_rows_cute(source, values, scale_rows, scale_mma, *, value_order="linear", expected_m=None, min_amax=0.0,
                                 physical_k=None) -> None:
        assert source.dtype == torch.bfloat16 and source.ndim == 2 and source.is_contiguous()
        T = source.shape[0]
        assert expected_m is None or T <= expected_m
        q, s = H.kernel.rows_quant(bits_of(source), zero_byte=0)
        values.numpy()[:T] = q
        scale_rows.numpy()[:T] = s

    calls = dict(compact=0, compact_pairs=0, planned=0)

    def launch_w4a8_compact_micro(*, scratch, a, topk_ids, topk_weights, w13, w13_scales, w2, w2_scales, alpha1, alpha2, input_scale,
                                  down_scale, max_tokens, num_topk, swiglu_limit, fast_math, _prepared_kernel=None,
                                  _prepared_quantize=None, max_active_clusters=None, csf_inline=False, activation="silu"):
        assert activation == "situ" and swiglu_limit is None and a.dtype == torch.bfloat16 and a.is_contiguous()
        assert topk_ids.dtype == torch.int32 and topk_weights.dtype == torch.float32
        cap, k, num_tokens = int(max_tokens), int(a.shape[1]), int(a.shape[0])
        experts = int(alpha1.numel())
        assert alpha2.numel() == experts and input_scale.numel() == 1 and down_scale.numel() == 1 and num_tokens <= cap
        n = (2 * w2.numel() * w2.element_size()) // (experts * k)
        assert n == ir, (n, ir)
        layout = _layout(cap, num_topk, k, n)
        storage = scratch.view(torch.uint8).reshape(-1)
        assert storage.numel() >= layout["total"][1]

        def region(name):
            off, size = layout[name]
            return storage.narrow(0, off, size)

        values = region("a_values").view(cap, k)
        scale_rows = region("a_scales").view(cap, k // 32)
        route = region("route_output").view(torch.bfloat16).view(cap * num_topk, k)
        if _prepared_quantize is None:
            quantize_mxfp8_rows_cute(a, values, scale_rows, region("a_mma_scales"), expected_m=cap)
        else:
            _prepared_quantize(a, values, scale_rows, region("a_mma_scales"))
        ids = topk_ids.reshape(-1).numpy()[: num_tokens * num_topk]         # read after the quant: the publish wrote them
        wts = topk_weights.reshape(-1).numpy()[: num_tokens * num_topk]
        live = [p for p in range(len(ids)) if 0 <= ids[p] < experts]
        rows = expert_rows([slot_record(w13, w13_scales, w2, w2_scales, int(ids[p]), experts) for p in live],
                           [p // num_topk for p in live], [wts[p] for p in live], values.numpy()[:num_tokens], scale_rows.numpy()[:num_tokens])
        rb = bits_of(route)   # a view: the route region of the workspace
        rb[: num_tokens * num_topk] = 0
        if live:
            rb[live] = rows
        calls["compact"] += 1
        calls["compact_pairs"] += len(live)
        return route.narrow(0, 0, num_tokens * int(num_topk))

    def compile_w4a16_topk_sum(*, m, topk, hidden_size, element_dtype="bf16", full_rotation=False, intermediate_hadamard=False,
                               num_experts=0, route_num_experts=0, route_ids_dtype=torch.int32, use_expert_map=False,
                               broadcast_svh=False, float32_output=False):
        assert topk == TOPK and hidden_size == HID and element_dtype == "bf16" and not float32_output
        return types.SimpleNamespace(broadcast_svh=False, compiled=None)

    def _w4a16_topk_sum_launch_flat(fc2_out, output, m, topk, hidden_size, element_dtype, stream_int, *, full_rotation=False,
                                    intermediate_hadamard=False, num_experts=0, topk_weights=None, route_expert_ids=None,
                                    expert_map=None, svh_table=None, launcher=None) -> None:
        assert route_expert_ids is not None and launcher is not None and element_dtype == "bf16"
        out = sum_rows(bits_of(fc2_out)[: m * topk], route_expert_ids.reshape(-1).numpy()[: m * topk], m)
        bits_of(output)[:] = out

    def mod(name: str, **attrs):
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        sys.modules[name] = m
        return m

    for name in ("b12x", "b12x.moe", "b12x.moe._shared", "b12x.moe._shared.kernels", "b12x.moe._shared.kernels.w4a16", "b12x._lib",
                 "b12x._lib.quant", "b12x.moe.fused_moe", "vllm", "vllm.model_executor", "vllm.model_executor.layers",
                 "vllm.model_executor.layers.fused_moe"):
        mod(name)
    mod("b12x.moe._shared.kernels.w4a8_compact_micro", launch_w4a8_compact_micro=launch_w4a8_compact_micro,
        micro_scratch_nbytes=micro_scratch_nbytes)
    sys.modules["b12x.moe._shared.kernels"].w4a8_compact_micro = sys.modules["b12x.moe._shared.kernels.w4a8_compact_micro"]
    mod("b12x._lib.quant.mxfp8_rows", quantize_mxfp8_rows_cute=quantize_mxfp8_rows_cute)
    mod("b12x._lib.utils", current_cuda_stream=lambda: 0)
    mod("b12x.moe._shared.kernels.w4a16.kernel", _w4a16_topk_sum_launch_flat=_w4a16_topk_sum_launch_flat,
        compile_w4a16_topk_sum=compile_w4a16_topk_sum)
    b12x_impl = mod("b12x.moe.fused_moe._impl",
                    _w4a8_prepared_dict=lambda rep: {k: getattr(rep, k) for k in ("w13_rp", "w13_sfb", "w2_rp", "w2_sfb")})
    sys.modules["b12x.moe.fused_moe"]._impl = b12x_impl
    mod("vllm.distributed", get_tensor_model_parallel_rank=lambda: 0)
    mod("vllm.config", get_current_vllm_config=lambda: (_ for _ in ()).throw(RuntimeError("no vLLM here")))
    fused_moe = types.SimpleNamespace(Caps=lambda **kw: types.SimpleNamespace(**kw), plan=lambda caps: types.SimpleNamespace(caps=caps))
    mod("vllm.model_executor.layers.fused_moe.b12x", _require_b12x_fused_moe=lambda: fused_moe)

    # ---- the extension: the kernels' rules in Python --------------------------------------------------------------
    keep_alive = []

    def host_bytes(ptr: int, n: int) -> np.ndarray:
        return np.ctypeslib.as_array((ctypes.c_uint8 * n).from_address(ptr))

    class Ext:
        def alloc_pinned(self, nbytes):
            buf = (ctypes.c_uint8 * int(nbytes))()
            keep_alive.append(buf)
            return ctypes.addressof(buf)

        def host_register(self, ptr, nbytes): return 0
        def host_unregister(self, ptr): return 0

        def host_view(self, ptr, nbytes):
            return torch.from_numpy(host_bytes(int(ptr), int(nbytes)))

        def table_write(self, slot_table, experts, values):
            assert len(experts) == len(values) <= 64
            for e, v in zip(experts, values):
                slot_table[int(e)] = int(v)

        def _repack(self, rec, idx, pools, slot):
            n13, s13, n2, s2 = lay.logical(rec)   # the kernel's rule: FP4 -0 codes become +0, as before a preparation
            for name, t, row in zip(("w13", "w13s", "w2", "w2s"), pools, lay.prepare(canonicalize(n13), s13, canonicalize(n2), s2)):
                assert np.array_equal(idx[name].numpy(), lay.idx[name]), f"the {name} table handed to the repack is not the {name} layout"
                assert 0 <= slot < t.shape[0]
                t[slot].contiguous().view(torch.uint8).numpy()[:] = row

        def repack_record(self, record, i13, i13s, i2, i2s, p13, p13s, p2, p2s, slot):
            self._repack(record.numpy().copy(), dict(w13=i13, w13s=i13s, w2=i2, w2s=i2s), (p13, p13s, p2, p2s), int(slot))

        def stage_records(self, staging, host_ptrs):
            assert len(host_ptrs) <= staging.shape[0] and staging.shape[1] == REC
            for i, p in enumerate(host_ptrs):
                assert p, "a null record pointer was staged"
                staging[i].numpy()[:] = host_bytes(int(p), REC)

        def repack_batch(self, staging, i13, i13s, i2, i2s, p13, p13s, p2, p2s, slots):
            assert len(slots) <= 256 and len(slots) <= staging.shape[0]
            for i, s in enumerate(slots):
                self._repack(staging[i].numpy().copy(), dict(w13=i13, w13s=i13s, w2=i2, w2s=i2s), (p13, p13s, p2, p2s), int(s))

        def promote_batch(self, staging, i13, i13s, i2, i2s, p13, p13s, p2, p2s, slot_table, host_ptrs, experts, slots):
            assert len(host_ptrs) == len(experts) == len(slots) and staging.numel() == REC
            for p, e, s in zip(host_ptrs, experts, slots):
                assert p, "a null record pointer was promoted"
                staging.numpy()[:] = host_bytes(int(p), REC)
                self._repack(staging.numpy().copy(), dict(w13=i13, w13s=i13s, w2=i2, w2s=i2s), (p13, p13s, p2, p2s), int(s))
                slot_table[int(e)] = int(s)

    ext = Ext()

    class CpuTier(HostTier):
        """The GPU side of the tier on the host: publish = the split against the slot table + a posted request,
        wait + inject = the ack + the rows into the route rows of the request's pairs."""

        def __init__(self, lib, n_layers, n_experts, pool, dispatcher_cpu, device, timeout_ms=500.0, vs1=1.0, vs2=1.0, main_cpu=None):
            super().__init__(lib, n_layers, n_experts, pool, dispatcher_cpu, vs1, vs2, main_cpu)
            self.ext, self.timeout_s = ext, timeout_ms / 1e3
            self._err, self._pending, self._rows, self.fail = 0, {}, {}, False

        def step_begin(self): pass

        def publish(self, layer, topk_ids, topk_weights, slot_table, a_values, a_scales, n_tokens, remapped):
            assert topk_ids.dim() == 2 and topk_ids.dtype == torch.int32 and remapped.dtype == torch.int32 and remapped.is_contiguous()
            ids, w, slot = topk_ids.reshape(-1).numpy(), topk_weights.reshape(-1).numpy(), slot_table.numpy()
            rm = np.where(ids >= 0, slot[np.clip(ids, 0, None)], -1).astype(np.int32)
            remapped.reshape(-1).numpy()[: len(ids)] = rm
            k = topk_ids.shape[1]
            miss = [p for p in range(len(ids)) if ids[p] >= 0 and rm[p] < 0]
            self._rows[layer] = miss
            self._pending[layer] = self.post(layer, [(p // k, int(ids[p]), float(w[p])) for p in miss], a_values.numpy()[:n_tokens],
                                             a_scales.numpy()[:n_tokens], all_ids=ids.tolist())
            return remapped

        def wait_inject(self, layer, route_output):
            assert route_output.dtype == torch.bfloat16 and route_output.shape[1] == HID
            if self._err:
                return
            if self.fail:
                self._err = 1   # CPU_TIER_ERR_TIMEOUT
                return
            st = self.wait(layer, self._pending[layer], timeout_s=self.timeout_s)
            if st != 0:
                self._err = 16 + st
                return
            rows = self._rows[layer]
            if rows:
                bits_of(route_output)[rows] = self.staging[layer][: len(rows)]

        def error(self): return self._err
        def clear_error(self): self._err = 0

    if args.ext == "python":
        mod("cpu_tier_gpu", CpuTier=CpuTier, cuda_ext=lambda tp=8: ext, tier_ext=lambda device, tp=8: ext)
    else:   # the real module: on a CPU device its tier_ext is the extension built for the host
        import cpu_tier_gpu
        assert cpu_tier_gpu.tier_ext(dev, TP).request_bytes() == H.lib.cpu_tier_request_bytes()

    import vllm_moet_k31_cpu_tier as RT   # reads the environment set above
    assert RT.ENABLED and RT.SPARE == SPARE and RT.SCRATCH_SLOTS == SCRATCH

    # ---- vLLM's side: the layer, the experts object, the patched call sequence ---------------------------------------
    class Prepared:
        def __init__(self, w1, w1s, w2, w2s):
            rows = w1.shape[0]
            out = [np.zeros((rows, lay.n[k] // (2 if k in ("w13", "w2") else 1)), dtype=np.uint8) for k in ("w13", "w13s", "w2", "w2s")]
            for s in range(rows):
                prep = lay.prepare(canonicalize(w1[s].numpy().reshape(-1)), w1s[s].numpy().reshape(-1),
                                   canonicalize(w2[s].numpy().reshape(-1)), w2s[s].numpy().reshape(-1))
                for o, p in zip(out, prep):
                    o[s] = p
            self.rep = types.SimpleNamespace(w13_rp=torch.from_numpy(out[0]), w13_sfb=torch.from_numpy(out[1]),
                                             w2_rp=torch.from_numpy(out[2]), w2_sfb=torch.from_numpy(out[3]))
            self.w1_fp4, self.plan, self.num_experts = self.rep.w13_rp, object(), rows

        def representation_for(self, mode):
            assert mode == "w4a8_mx"
            return self.rep

    class Impl:
        def __init__(self):
            self.quant_config = types.SimpleNamespace(_w1=types.SimpleNamespace(scale=None), _w2=types.SimpleNamespace(scale=None))
            self.moe_config = types.SimpleNamespace(in_dtype=torch.bfloat16)
            self._quant_mode, self.prepared = "w4a8_mx", None

        def _prepare_experts(self, *, w1, w2, activation, params_dtype):
            return Prepared(w1, self.quant_config._w1.scale, w2, self.quant_config._w2.scale)

        def _prepared(self):
            return self.prepared

        def _swiglu_params(self, activation):
            return None, None, None

    def run_plan(*, plan, scratch, hidden_states, prepared, topk_weights, topk_ids, output, unit_scale_contract):
        """vLLM's planned b12x run: every pair with a slot id >= 0 from `prepared`, summed per token."""
        T = hidden_states.shape[0]
        aq, as_ = H.kernel.rows_quant(bits_of(hidden_states), zero_byte=0)
        ids, wts = topk_ids.reshape(-1).numpy(), topk_weights.reshape(-1).numpy()
        rep = prepared.rep
        live = [p for p in range(len(ids)) if ids[p] >= 0]
        rows = np.zeros((len(ids), HID), dtype=np.uint16)
        if live:
            rows[live] = expert_rows([slot_record(rep.w13_rp, rep.w13_sfb, rep.w2_rp, rep.w2_sfb, int(ids[p]), prepared.num_experts) for p in live],
                                     [p // TOPK for p in live], [wts[p] for p in live], aq, as_)
        bits_of(output)[:] = sum_rows(rows, ids, T)
        calls["planned"] += 1

    layers = []
    for ml in L_MODEL:   # the model's construction: Mxfp4MoEMethod.create_weights
        layer = types.SimpleNamespace(layer_name=f"language_model.model.layers.{ml}.block_sparse_moe.experts", global_num_experts=E,
                                      activation="situ", ml=ml)
        n = RT.on_create_weights(layer, E, HID, ir)
        assert n == (E if case == "dummy" else RESIDENT + SPARE), n
        layer.w13 = torch.zeros(n, 2 * ir, HID // 2, dtype=torch.uint8)
        layer.w13s = torch.zeros(n, 2 * ir, HID // 32, dtype=torch.uint8)
        layer.w2 = torch.zeros(n, HID, ir // 2, dtype=torch.uint8)
        layer.w2s = torch.zeros(n, HID, ir // 32, dtype=torch.uint8)
        layers.append(layer)
    for layer in layers:   # the loader: an expert goes to its local row, or nowhere
        for e in range(E):
            if case == "dummy":
                s = e
            else:
                s = layer._map_global_expert_id_to_local_expert_id(e)
                if s < 0 or (case in ("store-residents", "store-tail") and e != 0):   # a checkpoint that keeps one expert per layer
                    continue
            n13, s13, n2, s2 = lay.logical(records[layer.ml][e])
            layer.w13[s] = torch.from_numpy(n13.reshape(2 * ir, HID // 2).copy())
            layer.w13s[s] = torch.from_numpy(s13.reshape(2 * ir, HID // 32).copy())
            layer.w2[s] = torch.from_numpy(n2.reshape(HID, ir // 2).copy())
            layer.w2s[s] = torch.from_numpy(s2.reshape(HID, ir // 32).copy())
    impls = []
    for layer in layers:   # B12xExperts.process_weights_after_loading, as patched
        impl = Impl()
        impl.quant_config._w1.scale, impl.quant_config._w2.scale = layer.w13s, layer.w2s
        w1, w2 = layer.w13, layer.w2
        sub = RT.on_process_weights(impl, layer, layer.w13, layer.w2, impl.quant_config._w1.scale, impl.quant_config._w2.scale)
        assert sub is not None
        w1, w2, impl.quant_config._w1.scale, impl.quant_config._w2.scale = sub
        impl.prepared = impl._prepare_experts(w1=w1, w2=w2, activation=layer.activation, params_dtype=torch.bfloat16)
        impls.append(impl)
    RT.on_warmup(impls[0], layers[0], (1, 2, 64))   # B12xExperts.warmup_launches, as patched

    def apply(li, x, ids, wts, out):   # B12xExperts.apply, as patched
        if RT.apply_compact(impls[li], x, ids, wts, out):
            return
        ids2 = RT.on_apply(impls[li], x, ids, wts)
        run_plan(plan=None, scratch=None, hidden_states=x, prepared=impls[li].prepared, topk_weights=wts, topk_ids=ids2, output=out,
                 unit_scale_contract=False)
        RT.on_apply_end(impls[li], x, wts, out, run_plan, lambda plan: 1024)

    def reference(ml, x, ids, wts) -> np.ndarray:
        """The all-resident layer output: every routed pair from the checkpoint's record."""
        T = x.shape[0]
        aq, as_ = H.kernel.rows_quant(bits_of(x), zero_byte=0)
        i, w = ids.reshape(-1).numpy(), wts.reshape(-1).numpy()
        live = [p for p in range(len(i)) if i[p] >= 0]
        rows = np.zeros((len(i), HID), dtype=np.uint16)
        rows[live] = expert_rows([records[ml][int(i[p])] for p in live], [p // TOPK for p in live], [w[p] for p in live], aq, as_)
        return sum_rows(rows, i, T)

    # routing with locality: per layer a hot set that drifts, so that the second-miss window admits promotions
    hot = {li: list(rng.permutation(E)[:24]) for li in range(len(layers))}

    def routing(li, T):
        ids = np.empty((T, TOPK), dtype=np.int32)
        for t in range(T):
            pick = list(rng.permutation(hot[li])[:13]) + list(rng.permutation([e for e in range(E) if e not in hot[li]])[:3])
            ids[t] = rng.permutation(pick)
        if rng.random() < 0.15:
            hot[li][int(rng.integers(len(hot[li])))] = int(rng.choice([e for e in range(E) if e not in hot[li]]))
        return ids

    bad = n_calls = cpu_pairs = n_debug = 0
    t0 = time.perf_counter()
    for step in range(args.steps):
        T = 2 if step % 5 == 4 else 1
        x = torch.from_numpy(hidden(T, rng, "realistic").view(np.int16).copy()).view(torch.bfloat16)
        RT.DEBUG_COMPACT = step % DEBUG_EVERY == DEBUG_EVERY - 1   # the runtime's own all-resident check, on some steps
        n_debug += len(layers) if RT.DEBUG_COMPACT else 0
        RT.runner_before_step()
        for li, layer in enumerate(layers):
            ids_np = routing(li, T)
            if step % 7 == 3:
                ids_np[0, 5] = -1   # a padded route
            ids = torch.from_numpy(ids_np)
            wts = torch.from_numpy(rng.uniform(0.02, 0.4, (T, TOPK)).astype(np.float32))
            out = torch.zeros(T, HID, dtype=torch.bfloat16)
            slots_before = RT.S.pools[li].slot_table.numpy().copy() if RT.S.pools else None
            apply(li, x, ids, wts, out)
            if slots_before is not None:
                cpu_pairs += int(((ids_np >= 0) & (slots_before[np.clip(ids_np, 0, None)] < 0)).sum())
            n_calls += 1
            if not np.array_equal(bits_of(out), reference(layer.ml, x, ids, wts)):
                bad += 1
                if bad <= 3:
                    print(f"  step {step} layer {li} T {T}: the layer output differs from the all-resident reference", flush=True)
        RT.runner_after_step()
    S = RT.S
    S.manager.copy.synchronize()
    mirrors_ok = all(np.array_equal(P.slot_table.numpy(), P.slot_of_expert) for P in S.pools)
    # a static resident stays where the CPU tier has no record of it (the store without the residents); where it
    # has one (dummy mode, a store of all experts) the resident is evictable like any other
    # (with the runtime's STORE_PINNED only the first residents of a layer are without a record: those must stay)
    pinned = int(RT.STORE_PINNED) if RT.STORE_PINNED != "" else RESIDENT
    static = sum(P.mapped(e) == i for li, P in enumerate(S.pools) for i, e in enumerate(residents[layers[li].ml]))
    stayed = sum(P.mapped(e) == i for li, P in enumerate(S.pools) for i, e in enumerate(residents[layers[li].ml][:pinned]))
    static_ok = stayed == pinned * len(layers) if case == "store" else True
    k = S.kpi
    RT.DEBUG_COMPACT = False
    dc_ok = (k.get("dc_calls", 0) == n_debug > 0 and k.get("dc_bad_out", 1) == 0 and k.get("dc_bad_rows_gpu", 1) == 0
             and k.get("dc_bad_rows_cpu", 1) == 0 and k.get("dc_cpu_pairs", 0) > 0)
    promos = S.manager.stats["promotions"]
    print(f"{case}: {args.steps} decode steps x {len(layers)} layers in {time.perf_counter() - t0:.0f} s: {n_calls} layer outputs against the "
          f"all-resident reference, {bad} differ; {cpu_pairs} pairs computed by the CPU tier, {promos} promotions "
          f"({S.manager.stats}); slot tables == mirrors: {mirrors_ok}, static residents still in their slots: {static} of "
          f"{RESIDENT * len(layers)}{'' if static_ok else f' (the {pinned} without a record per layer must stay)'}; the runtime's own compact check: "
          f"{k.get('dc_calls', 0)} calls, mismatches outputs {k.get('dc_bad_out')}, rows gpu {k.get('dc_bad_rows_gpu')} cpu "
          f"{k.get('dc_bad_rows_cpu')}", flush=True)
    ok = bad == 0 and mirrors_ok and static_ok and dc_ok and promos > 0 and cpu_pairs > 0

    # the streamed prefill: 24 tokens, more missing experts than scratch slots. Expected bit for bit: the resident
    # pairs' sum, then one partial sum per round of the sorted missing experts, added as bf16 in that order.
    def to_bf16(bits: np.ndarray):
        return torch.from_numpy(bits.view(np.int16).copy()).view(torch.bfloat16)

    def prefill_expected(ml, x, ids, wts, slot_table: np.ndarray):
        T = x.shape[0]
        aq, as_ = H.kernel.rows_quant(bits_of(x), zero_byte=0)
        i, w = ids.reshape(-1).numpy(), wts.reshape(-1).numpy()
        rows = expert_rows([records[ml][int(e)] for e in i], [p // TOPK for p in range(len(i))], list(w), aq, as_)
        missing = sorted(set(int(e) for e in i if slot_table[e] < 0))
        total = to_bf16(sum_rows(rows, np.where(slot_table[i] >= 0, i, -1), T))
        rounds = [missing[r0:r0 + SCRATCH] for r0 in range(0, len(missing), SCRATCH)]
        if RT.PREFILL_FP32 and rounds:   # the partial sums added in fp32, one rounding to bf16 at the end
            acc = total.to(torch.float32)
            for rnd in rounds:
                acc.add_(to_bf16(sum_rows(rows, np.where(np.isin(i, rnd), i, -1), T)).to(torch.float32))
            total = acc.to(torch.bfloat16)
        else:
            for rnd in rounds:
                total.add_(to_bf16(sum_rows(rows, np.where(np.isin(i, rnd), i, -1), T)))
        return bits_of(total), len(missing), len(rounds)

    bad_pf = n_pf = streamed = rounds_seen = 0
    worst = 0.0
    calls_before = S.scratch.calls if S.scratch is not None else 0
    for it in range(3):
        T = 24
        x = torch.from_numpy(hidden(T, rng, "realistic").view(np.int16).copy()).view(torch.bfloat16)
        for li, layer in enumerate(layers):
            ids = torch.from_numpy(np.stack([rng.permutation(E)[:TOPK] for _ in range(T)]).astype(np.int32))
            wts = torch.from_numpy(rng.uniform(0.02, 0.4, (T, TOPK)).astype(np.float32))
            out = torch.zeros(T, HID, dtype=torch.bfloat16)
            exp, n_missing, n_rounds = prefill_expected(layer.ml, x, ids, wts, S.pools[li].slot_table.numpy().copy())
            apply(li, x, ids, wts, out)
            n_pf += 1
            streamed += n_missing
            rounds_seen += n_rounds
            bad_pf += int(not np.array_equal(bits_of(out), exp))
            ref = to_bf16(reference(layer.ml, x, ids, wts)).float()
            worst = max(worst, float((out.float() - ref).abs().max() / ref.abs().max()))
    sc = S.scratch
    print(f"{case}: streamed prefill, {n_pf} calls of 24 tokens: {streamed} missing experts in {rounds_seen} rounds of <= {SCRATCH} "
          f"(the runtime counted {sc.experts_streamed} / {sc.rounds}); outputs that differ from the resident run + the rounds added "
          f"in order: {bad_pf}; against the one-sum all-resident reference: {worst:.2e} of its magnitude (rounding of the partial "
          f"sums)", flush=True)
    ok &= (bad_pf == 0 and worst < 2e-2 and rounds_seen > n_pf and sc.calls - calls_before == n_pf
           and sc.experts_streamed == streamed and sc.rounds == rounds_seen)

    # fail closed: the tier stops answering -> the error word -> the runner hook raises
    if args.ext == "python":
        S.tier.fail = True
    else:   # the dispatcher stopped: the wait kernel times out (a short bound for this one call)
        S.tier.stop()
        timeout_ns, S.tier.timeout_ns = S.tier.timeout_ns, 300_000_000
    x = torch.from_numpy(hidden(1, rng, "realistic").view(np.int16).copy()).view(torch.bfloat16)
    RT.runner_before_step()
    os.environ[PREFIX + "_DEBUG_COMPACT"] = "0"
    RT.DEBUG_COMPACT = False
    apply(0, x, torch.from_numpy(routing(0, 1)), torch.full((1, TOPK), 0.1, dtype=torch.float32), torch.zeros(1, HID, dtype=torch.bfloat16))
    try:
        RT.runner_after_step()
        raised = False
    except RuntimeError as ex:
        raised = "failed closed" in str(ex)
    print(f"{case}: a tier that does not answer: the runner hook raised: {raised} (error word {S.tier.error()})", flush=True)
    ok &= raised
    S.tier.clear_error()
    if args.ext == "python":
        S.tier.fail = False
    else:
        S.tier.timeout_ns = timeout_ns
        S.tier.restart_from_device()
    print(f"{case} (--ext {args.ext}): {'PASS' if ok else 'FAIL'}; stand-in calls: compact {calls['compact']} "
          f"({calls['compact_pairs']} pairs), planned {calls['planned']}", flush=True)
    return 0 if ok else 1   # the runtime's exit hook stops and closes the tier


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scratch", required=True, help="a directory on a real filesystem (the store's files)")
    ap.add_argument("--cpus", default="2-7")
    ap.add_argument("--dispatcher-cpu", type=int, default=1)
    ap.add_argument("--main-cpu", type=int, default=0)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--cases", default="dummy,store,store-residents,store-tail")
    ap.add_argument("--ext", default="host", choices=("host", "python"), help="what plays the extension's kernels")
    ap.add_argument("--child", default="", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.child:
        os.sched_setaffinity(0, {args.main_cpu})
        return child(args)
    failed = []
    for case in args.cases.split(","):
        scratch = os.path.join(args.scratch, case)
        os.makedirs(scratch, exist_ok=True)
        cmd = [sys.executable, "-B", os.path.abspath(__file__), "--scratch", scratch, "--cpus", args.cpus, "--dispatcher-cpu",
               str(args.dispatcher_cpu), "--main-cpu", str(args.main_cpu), "--steps", str(args.steps), "--ext", args.ext,
               "--child", case]
        if subprocess.run(cmd).returncode != 0:
            failed.append(case)
    print("PASS" if not failed else f"FAIL ({', '.join(failed)})")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
