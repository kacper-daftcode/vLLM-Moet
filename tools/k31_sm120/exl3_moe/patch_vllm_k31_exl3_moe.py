#!/usr/bin/env python3
"""Idempotent, `--check`-Verified, 100% Opt-In Patcher Wiring Plan M3d / M3a EXL3 MoE
(`k31_exl3_moe_runtime.py`) into `/opt/vllm-moet/k31/cpu_tier/vllm_moet_k31_cpu_tier.py`.

100% Opt-In Contract:
  - Controlled solely by `VLLM_MOET_K31_EXL3_MOE_DIR` (default `""`).
  - When `VLLM_MOET_K31_EXL3_MOE_DIR` is empty/unset: `EXL3_MOE_ENABLED = False`, ZERO
    imports of `k31_exl3_moe_runtime`, ZERO behavior change, 100% bit-exact untouched MXFP4 `r12`!
  - When `VLLM_MOET_K31_EXL3_MOE_DIR=<pack_dir>` is set:
      * Loads per-rank 16B-aligned `.exl3` arenas (`m3d_573` or `m3a_605`), populates GPU
        `ptab` & `k_map[92, 896]` (`0`=cold MXFP4 on CPU-tier, `3`=K3, `4`=K4).
      * Allocates only 1 dummy MXFP4 placeholder row per layer (`~200 MB` vs `~74 GiB`!),
        forces static placement (`MAX_PROMOTIONS=0`, `PREFILL_WARM=0`, `SPARE=0`), and populates
        `ResidentPool.slot_table` identically to `k_map > 0` (`0` cold-expert leak!).
      * Decode (`T <= 8`, FULL CUDA-graph safe): dispatches `libk31_exl3_moe_sm120.so`
        (`k31_exl3_wide_layer_mixed4_c`) for resident EXL3 experts in parallel with `cpu_tier`
        on cold misses.
      * Prefill (`T > 8`): runs the 4 `CUBIT_VERIFY=1` native SM120 `x4c` SASS cubins
        (`uk3/uk4/dk3/dk4` via `libk31_exl3_x4c_bridge.so`, automatic fallback to
        `libk31_exl3_moe_sm120.so` L2-chunked FP16 unpack + `F.grouped_mm`) on resident EXL3
        experts, while streaming cold MXFP4 misses via `r12`'s existing 2-stream ping-pong
        scratch pool + optional Zen 4 `PREFILL_CPU_TAIL`.

Usage:
  python3 patch_vllm_k31_exl3_moe.py --check
  python3 patch_vllm_k31_exl3_moe.py --cpu-tier-dir /opt/vllm-moet/k31/cpu_tier
"""
from __future__ import annotations

import argparse
import py_compile
import shutil
import sys
from pathlib import Path

MARKER = "[vllm-moet] k31 plan-m3 exl3-moe"
DEFAULT_CPU_TIER_DIR = Path("/opt/vllm-moet/k31/cpu_tier")
_THIS_DIR = Path(__file__).resolve().parent


def _apply_edits(path: Path, edits: list[tuple[str, str, str]], check: bool) -> bool:
    """Apply exact anchor-based edits idempotently. Returns True if modified (or would modify)."""
    if not path.is_file():
        raise FileNotFoundError(f"Missing target file: {path}")
    src = path.read_text(encoding="utf-8")
    cur = src
    changed = False
    for desc, old, new in edits:
        if new in cur:
            continue
        if old not in cur:
            raise RuntimeError(
                f"Anchor mismatch in {path} for '{desc}': expected snippet not found "
                f"(and patched snippet not already present)."
            )
        cnt = cur.count(old)
        if cnt != 1:
            raise RuntimeError(
                f"Anchor ambiguity in {path} for '{desc}': matched {cnt} times (expected 1)."
            )
        cur = cur.replace(old, new, 1)
        changed = True
    if changed and not check:
        path.write_text(cur, encoding="utf-8")
    tag = "OK-PATCHED" if not changed else ("WOULD-PATCH" if check else "PATCHED")
    print(f"[{tag:11s}] {path}", flush=True)
    return changed


def edits_vllm_moet_k31_cpu_tier() -> list[tuple[str, str, str]]:
    """Exact idempotent edits against r12 `/opt/vllm-moet/k31/cpu_tier/vllm_moet_k31_cpu_tier.py`."""

    # 1. Opt-in env vars (default empty = 100% untouched MXFP4 r12!)
    old_env = 'PREFILL_FUSED_ACC = os.environ.get("VLLM_MOET_K31_PREFILL_FUSED_ACC", "1") != "0"'
    new_env = (
        'PREFILL_FUSED_ACC = os.environ.get("VLLM_MOET_K31_PREFILL_FUSED_ACC", "1") != "0"\n'
        f'# {MARKER}: 100% opt-in Plan M3d / M3a EXL3 MoE runtime (default empty = untouched MXFP4 r12!)\n'
        'EXL3_MOE_DIR = os.environ.get("VLLM_MOET_K31_EXL3_MOE_DIR", "").strip()\n'
        'EXL3_MOE_ENABLED = bool(EXL3_MOE_DIR)\n'
        'EXL3_MOE_PREFILL_BACKEND = os.environ.get("VLLM_MOET_K31_EXL3_PREFILL_BACKEND", "auto").strip()\n'
        'EXL3_MOE_CUBIN_DIR = os.environ.get("VLLM_MOET_K31_EXL3_CUBIN_DIR", "").strip()\n'
        'EXL3_MOE_SO = os.environ.get("VLLM_MOET_K31_EXL3_MOE_SO", "").strip()\n'
        'EXL3_MOE_X4C_SO = os.environ.get("VLLM_MOET_K31_EXL3_X4C_SO", "").strip()\n'
        'EXL3_MOE_FAST_MATH = os.environ.get("VLLM_MOET_K31_EXL3_FAST_MATH", "1") != "0"'
    )

    # 2. _State fields + lazy EXL3 runtime helper
    old_state = """        self.capture: dict = {}                     # CAPTURE_DIR: li -> dict(H, count, rows, kept, phase, written, r)
        self.capture_on = False                     # CAPTURE_DIR/begin has been seen
        self.capture_failed = False                 # an exception in the capture: it is off for good"""
    new_state = f"""        self.capture: dict = {{}}                     # CAPTURE_DIR: li -> dict(H, count, rows, kept, phase, written, r)
        self.capture_on = False                     # CAPTURE_DIR/begin has been seen
        self.capture_failed = False                 # an exception in the capture: it is off for good
        # {MARKER}
        self.exl3_rt = None                         # K31Exl3MoERuntime when EXL3_MOE_ENABLED
        self.exl3_cpu_route = None                  # [COMPACT_MAX_TOKENS * TOPK, HID] bf16 cold-miss inject buf
        self.exl3_cpu_out = None                    # [COMPACT_MAX_TOKENS, HID] bf16 cold-miss reduced buf
        self.exl3_quant_bufs: dict = {{}}             # T -> (a_values, a_scales, a_mma) for CUDA-graph publish"""

    # 3. _residents_of: when EXL3_MOE_ENABLED, read exact resident_ids from layerXX.exl3 header
    old_res = """def _residents_of(model_layer: int, E: int) -> list:
    global _PLACEMENT
    placement = _env("PLACEMENT")"""
    new_res = f"""def _exl3_runtime():
    # {MARKER}: lazy opt-in EXL3 MoE runtime initializer
    if S.exl3_rt is None:
        from k31_exl3_moe_runtime import K31Exl3MoERuntime
        S.exl3_rt = K31Exl3MoERuntime(
            EXL3_MOE_DIR,
            cubin_dir=(EXL3_MOE_CUBIN_DIR or None),
            exl3_moe_so=(EXL3_MOE_SO or None),
            x4c_bridge_so=(EXL3_MOE_X4C_SO or None),
            prefill_backend=EXL3_MOE_PREFILL_BACKEND,
            fast_math=EXL3_MOE_FAST_MATH,
        )
    return S.exl3_rt


def _exl3_quant_bufs(C: "_Compact", T: int, device: torch.device):
    # {MARKER}: preallocated MXFP8 quant views for CUDA-graph-safe publish alongside EXL3 decode
    bufs = S.exl3_quant_bufs.get(T)
    if bufs is not None:
        return bufs
    if T not in C.scratch:
        C.scratch[T] = torch.zeros(C.CM.micro_scratch_nbytes(T, HID, S.I, TOPK), dtype=torch.uint8, device=device)
    layout = C.CM._layout(T, TOPK, HID, S.I)
    sc = C.scratch[T]
    def _v(name, dt, shape):
        off, sz = layout[name]
        return sc[off : off + sz].view(dt).view(*shape)
    bufs = (
        _v("a_values", torch.uint8, (T, HID)),
        _v("a_scales", torch.uint8, (T, HID // 32)),
        _v("a_mma_scales", torch.uint8, (layout["a_mma_scales"][1],)),
    )
    S.exl3_quant_bufs[T] = bufs
    return bufs


def _residents_of(model_layer: int, E: int) -> list:
    global _PLACEMENT
    if EXL3_MOE_ENABLED:  # {MARKER}
        from k31_exl3_moe_runtime import K31Exl3MoEArenaLoader
        hdr = K31Exl3MoEArenaLoader.inspect_layer_header(EXL3_MOE_DIR, _rank(), model_layer)
        return [int(e) for e in hdr["resident_ids"] if int(e) < E]
    placement = _env("PLACEMENT")"""

    # 4. _register & on_create_weights: force spare=0 & return 1-row MXFP4 placeholder when EXL3_MOE_ENABLED
    old_create = """    cfg = _LayerCfg(li, getattr(layer, "layer_name", f"layer{li}"), ml, E, _residents_of(ml, E), SPARE)
    S.cfgs[id(layer)] = cfg
    S.layers.append(cfg)
    S.E = E
    return cfg


def _slot_mapper(cfg: _LayerCfg):
    def map_global_to_local(expert_id: int) -> int:
        return cfg.slot_of.get(int(expert_id), -1)
    return map_global_to_local


# ---------------------------------------------------------------------------------------------------------------
# called from Mxfp4MoEMethod.create_weights (store mode: the parameters get R rows, the loader maps experts to slots)
# ---------------------------------------------------------------------------------------------------------------
def on_create_weights(layer, num_experts: int, hidden_size: int, intermediate_size_per_partition: int) -> int:
    if not ENABLED or not is_target_layer(layer):
        return num_experts
    name = getattr(layer, "layer_name", "?")
    tp = _geometry(hidden_size, intermediate_size_per_partition)
    if tp == 0:
        _log(f"layer {name}: hidden {hidden_size} / intermediate {intermediate_size_per_partition} per rank is not a "
             f"slice geometry the CPU kernel computes ({HID} / {INTER // 8} or {INTER // 4}); left on the GPU")
        S.skip.add(id(layer))
        return num_experts
    _set_geometry(tp, name)
    cfg = _register(layer, num_experts)
    if not STORE:
        return num_experts   # dummy mode: every expert is loaded, the subset is picked at process_weights time
    layer._map_global_expert_id_to_local_expert_id = _slot_mapper(cfg)
    _log(f"layer {cfg.name} -> hybrid layer {cfg.li}: parameters for {cfg.R} slots ({len(cfg.residents)} resident experts of "
         f"{num_experts} + {SPARE} spare); the loader skips the rest")
    return cfg.R"""

    new_create = f"""    cfg = _LayerCfg(li, getattr(layer, "layer_name", f"layer{{li}}"), ml, E, _residents_of(ml, E), 0 if EXL3_MOE_ENABLED else SPARE)
    S.cfgs[id(layer)] = cfg
    S.layers.append(cfg)
    S.E = E
    return cfg


def _slot_mapper(cfg: _LayerCfg):
    def map_global_to_local(expert_id: int) -> int:
        return cfg.slot_of.get(int(expert_id), -1)
    return map_global_to_local


# ---------------------------------------------------------------------------------------------------------------
# called from Mxfp4MoEMethod.create_weights (store mode: the parameters get R rows, the loader maps experts to slots)
# ---------------------------------------------------------------------------------------------------------------
def on_create_weights(layer, num_experts: int, hidden_size: int, intermediate_size_per_partition: int) -> int:
    if not ENABLED or not is_target_layer(layer):
        return num_experts
    name = getattr(layer, "layer_name", "?")
    tp = _geometry(hidden_size, intermediate_size_per_partition)
    if tp == 0:
        _log(f"layer {{name}}: hidden {{hidden_size}} / intermediate {{intermediate_size_per_partition}} per rank is not a "
             f"slice geometry the CPU kernel computes ({{HID}} / {{INTER // 8}} or {{INTER // 4}}); left on the GPU")
        S.skip.add(id(layer))
        return num_experts
    _set_geometry(tp, name)
    cfg = _register(layer, num_experts)
    if EXL3_MOE_ENABLED:  # {MARKER}: resident weights live in EXL3 arenas; keep 1-row MXFP4 placeholder!
        layer._map_global_expert_id_to_local_expert_id = lambda _eid: -1
        _log(f"layer {{cfg.name}} -> EXL3 hybrid layer {{cfg.li}}: {{len(cfg.residents)}} resident EXL3 experts "
             f"from {{EXL3_MOE_DIR}} (1-row MXFP4 placeholder, MAX_PROMOTIONS=0)")
        return 1
    if not STORE:
        return num_experts   # dummy mode: every expert is loaded, the subset is picked at process_weights time
    layer._map_global_expert_id_to_local_expert_id = _slot_mapper(cfg)
    _log(f"layer {{cfg.name}} -> hybrid layer {{cfg.li}}: parameters for {{cfg.R}} slots ({{len(cfg.residents)}} resident experts of "
         f"{{num_experts}} + {{SPARE}} spare); the loader skips the rest")
    return cfg.R"""

    # 5. _create_tier_if_needed: force promotions=0, skip eager MXFP4 _attach & DECODE_PCIE_SPLIT, alloc EXL3 helper bufs
    old_create_tier = """    promotions = MAX_PROMOTIONS"""
    new_create_tier = f"""    promotions = 0 if EXL3_MOE_ENABLED else MAX_PROMOTIONS  # {MARKER}: static EXL3 placement (MAX_PROMOTIONS=0)"""

    old_attach_loop = """    # Eagerly attach every hybrid layer's prepared pool so fast_pol + prefill warming work from the very first prefill
    for li_a, impl_a in list(S.impls.items()):
        if li_a not in S.weights and hasattr(impl_a, "_prepared"):
            try:
                if impl_a._prepared() is not None:
                    _attach(impl_a, li_a)
            except Exception:
                pass
    if S.compact is None:   # the b12x warmup may have created it already (and compiled its kernels)
        S.compact = _Compact(device)
    if (DECODE_PCIE_SPLIT and store_uva_mapped and S.layout is not None and SCRATCH_SLOTS > 0
            and not tail and device.type == 'cuda' and hasattr(ext, 'publish_split')):"""

    new_attach_loop = f"""    # Eagerly attach every hybrid layer's prepared pool so fast_pol + prefill warming work from the very first prefill
    if not EXL3_MOE_ENABLED:  # {MARKER}: EXL3 mode holds resident weights in EXL3 arenas, not b12x MXFP4 pools
        for li_a, impl_a in list(S.impls.items()):
            if li_a not in S.weights and hasattr(impl_a, "_prepared"):
                try:
                    if impl_a._prepared() is not None:
                        _attach(impl_a, li_a)
                except Exception:
                    pass
    else:
        S.exl3_cpu_route = torch.zeros((COMPACT_MAX_TOKENS * TOPK, HID), dtype=torch.bfloat16, device=device)
        S.exl3_cpu_out = torch.empty((COMPACT_MAX_TOKENS, HID), dtype=torch.bfloat16, device=device)
        _exl3_info = _exl3_runtime().warmup(device, max_decode_tokens=COMPACT_MAX_TOKENS)
        _log(f"EXL3 MoE runtime ready: {{_exl3_runtime().summary()}} | warmup={{_exl3_info}}")
    if S.compact is None:   # the b12x warmup may have created it already (and compiled its kernels)
        S.compact = _Compact(device)
    if (not EXL3_MOE_ENABLED and DECODE_PCIE_SPLIT and store_uva_mapped and S.layout is not None and SCRATCH_SLOTS > 0
            and not tail and device.type == 'cuda' and hasattr(ext, 'publish_split')):"""

    # 6. on_process_weights: load per-layer .exl3 arenas onto GPU & populate ptab + k_map + ResidentPool.slot_table
    old_proc = """    if STORE:
        if int(w13.shape[0]) != cfg.R:
            raise RuntimeError(f"layer {cfg.name}: {w13.shape[0]} expert rows loaded, {cfg.R} slots expected (was "
                               f"Mxfp4MoEMethod.create_weights patched?)")
        _ensure_store()
        if li >= S.store.n_layers:   # the store is sized at the first call here: vLLM constructs every layer before
            raise RuntimeError(f"layer {cfg.name} was registered after the store was loaded for {S.store.n_layers} layers "
                               f"(a model whose layers are not all constructed before their weights are processed?)")
        how = "from the store"
        if STORE_RESIDENTS:
            secs = _fill_residents_from_store(cfg, w13, w2, w13_scale, w2_scale)
            how += f", the resident slots too ({secs:.1f} s)"
    elif _env("DUMMY_WEIGHTS", "0") == "1":
        _seed_dummy_weights(li, w13, w13_scale, w2, w2_scale)
    # -0 codes become +0 as vLLM does before b12x (dummy mode: the records below are then what prepare_weights sees)
    for packed in (w13, w2):
        mag = packed & 0x77
        nonzero = (mag | (mag >> 1) | (mag >> 2)) & 0x11
        packed.bitwise_and_(0x77 | (nonzero << 3))
    residents = cfg.residents
    if STORE:
        sub = (w13, w2, w13_scale, w2_scale)
        if SPARE:
            for t in sub:
                t[len(residents):] = 0   # spare slots: zeros until a promotion fills them"""

    new_proc = f"""    if EXL3_MOE_ENABLED:  # {MARKER}: load 16B-aligned .exl3 arenas -> GPU ptab + k_map, keep cold MXFP4 in store
        if STORE:
            _ensure_store()
            if li >= S.store.n_layers:
                raise RuntimeError(f"layer {{cfg.name}} was registered after the store was loaded for {{S.store.n_layers}} layers")
            how = f"EXL3 GPU arenas ({{EXL3_MOE_DIR}}) + cold MXFP4 store"
        else:
            how = f"EXL3 GPU arenas ({{EXL3_MOE_DIR}})"
        _st_exl3 = _exl3_runtime().load_layer(li, cfg.model_layer, rank=_rank(), device=w13.device)
        if set(_st_exl3.resident_ids) != set(cfg.residents):
            raise RuntimeError(f"layer {{cfg.name}}: EXL3 arena resident set mismatch ({{len(_st_exl3.resident_ids)}} vs {{len(cfg.residents)}})")
        residents = cfg.residents
        sub = (w13[:1], w2[:1], w13_scale[:1], w2_scale[:1])
    elif STORE:
        if int(w13.shape[0]) != cfg.R:
            raise RuntimeError(f"layer {{cfg.name}}: {{w13.shape[0]}} expert rows loaded, {{cfg.R}} slots expected (was "
                               f"Mxfp4MoEMethod.create_weights patched?)")
        _ensure_store()
        if li >= S.store.n_layers:   # the store is sized at the first call here: vLLM constructs every layer before
            raise RuntimeError(f"layer {{cfg.name}} was registered after the store was loaded for {{S.store.n_layers}} layers "
                               f"(a model whose layers are not all constructed before their weights are processed?)")
        how = "from the store"
        if STORE_RESIDENTS:
            secs = _fill_residents_from_store(cfg, w13, w2, w13_scale, w2_scale)
            how += f", the resident slots too ({{secs:.1f}} s)"
    elif _env("DUMMY_WEIGHTS", "0") == "1":
        _seed_dummy_weights(li, w13, w13_scale, w2, w2_scale)
    # -0 codes become +0 as vLLM does before b12x (dummy mode: the records below are then what prepare_weights sees)
    if not EXL3_MOE_ENABLED:
        for packed in (w13, w2):
            mag = packed & 0x77
            nonzero = (mag | (mag >> 1) | (mag >> 2)) & 0x11
            packed.bitwise_and_(0x77 | (nonzero << 3))
        residents = cfg.residents
    if EXL3_MOE_ENABLED:
        pass
    elif STORE:
        sub = (w13, w2, w13_scale, w2_scale)
        if SPARE:
            for t in sub:
                t[len(residents):] = 0   # spare slots: zeros until a promotion fills them"""

    # 7. on_warmup: prepare EXL3 decode workspace, x4c cubins, & cold-miss topk_sum/quant buffers BEFORE capture
    old_warmup = """    if li not in S.weights:
        with S.lock:
            _attach(experts_impl, li)
    if S.compact is None:
        S.compact = _Compact(S.weights[li].w13.device)
    done = []
    for T in sorted({int(c) for c in token_counts if 0 < int(c) <= COMPACT_MAX_TOKENS}):
        S.compact.prepare(T, S.weights[li])
        done.append(T)
    _log(f"compact SiTU kernels warmed up for token counts {done} (layer {li}, {S.weights[li].rows} slots)")
    if DECODE_PCIE_SPLIT and SCRATCH_SLOTS > 0 and S.I > 0 and S.rec > 0:
        sc_w = _scratch_pool(experts_impl, li, S.weights[li].w13.device)
        for T_w in done:
            S.compact.prepare(T_w, sc_w.weights_bufs[0])
    if WARM_ALL_TILES:
        _warm_dynamic_all_tiles(experts_impl, layer, li, token_counts)"""

    new_warmup = f"""    if EXL3_MOE_ENABLED:  # {MARKER}: warm EXL3 decode workspace + x4c cubins + cold-miss topk_sum BEFORE capture
        dev_w = S.pools[li].slot_table.device
        if S.compact is None:
            S.compact = _Compact(dev_w)
        done = []
        for T in sorted({{int(c) for c in token_counts if 0 < int(c) <= COMPACT_MAX_TOKENS}}):
            _exl3_quant_bufs(S.compact, T, dev_w)
            if S.compact.topk_sum is None:
                S.compact.topk_sum = S.compact._sum_compile(
                    m=T, topk=TOPK, hidden_size=HID, element_dtype="bf16",
                    route_ids_dtype=torch.int32, float32_output=False,
                )
            done.append(T)
        _exl3_runtime().warmup(dev_w, max_decode_tokens=COMPACT_MAX_TOKENS)
        _log(f"EXL3 MoE warmed up for decode token counts {{done}} (layer {{li}}, {{len(S.layers[li].residents)}} EXL3 residents)")
        return
    if li not in S.weights:
        with S.lock:
            _attach(experts_impl, li)
    if S.compact is None:
        S.compact = _Compact(S.weights[li].w13.device)
    done = []
    for T in sorted({{int(c) for c in token_counts if 0 < int(c) <= COMPACT_MAX_TOKENS}}):
        S.compact.prepare(T, S.weights[li])
        done.append(T)
    _log(f"compact SiTU kernels warmed up for token counts {{done}} (layer {{li}}, {{S.weights[li].rows}} slots)")
    if DECODE_PCIE_SPLIT and SCRATCH_SLOTS > 0 and S.I > 0 and S.rec > 0:
        sc_w = _scratch_pool(experts_impl, li, S.weights[li].w13.device)
        for T_w in done:
            S.compact.prepare(T_w, sc_w.weights_bufs[0])
    if WARM_ALL_TILES:
        _warm_dynamic_all_tiles(experts_impl, layer, li, token_counts)"""

    # 8. apply_compact: CUDA-graph-safe EXL3 decode (T<=8) + x4c/grouped_mm EXL3 prefill (T>8)
    old_apply_compact = """    li = getattr(experts_impl, "_moet_k31_layer", None)
    if li is None:
        return False
    T = int(hidden_states.shape[0])
    if T > COMPACT_MAX_TOKENS or int(topk_ids.shape[1]) != TOPK:
        return False"""

    new_apply_compact = f"""    li = getattr(experts_impl, "_moet_k31_layer", None)
    if li is None:
        return False
    T = int(hidden_states.shape[0])
    if EXL3_MOE_ENABLED:  # {MARKER}: opt-in EXL3 decode (T<=8, CUDA-graph safe) & prefill (T>8, x4c/grouped_mm)
        if not S.created:
            with S.lock:
                _create_tier_if_needed(hidden_states.device)
        if T <= COMPACT_MAX_TOKENS and int(topk_ids.shape[1]) == TOPK:
            C, P = S.compact, S.pools[li]
            a_val, a_sf, a_mma = _exl3_quant_bufs(C, T, hidden_states.device)
            if C.topk_sum is None:
                C.topk_sum = C._sum_compile(
                    m=T, topk=TOPK, hidden_size=HID, element_dtype="bf16",
                    route_ids_dtype=torch.int32, float32_output=False,
                )
            if T not in S.seen_compact:
                S.seen_compact.add(T)
                _log(f"EXL3 decode path with {{T}} tokens, layer {{li}} (CUDA-graph safe, MAX_PROMOTIONS=0)")
            if li == 0:
                S.tier.step_begin()
            remapped = S.remapped[li][: T * TOPK].view(T, TOPK)
            C.quantize_rows(hidden_states, a_val, a_sf, a_mma, expected_m=T)
            S.tier.publish(li, topk_ids, topk_weights, P.slot_table, a_val, a_sf, T, remapped)
            cpu_route = S.exl3_cpu_route[: T * TOPK]
            cpu_route.zero_()
            _exl3_runtime().decode(li, hidden_states, topk_ids, topk_weights, output, add_to_out=False)
            S.tier.wait_inject(li, cpu_route)
            cpu_out = S.exl3_cpu_out[:T]
            C.reduce(cpu_route, cpu_out, T, topk_ids)
            output.add_(cpu_out)
            return True
        # Prefill (T > COMPACT_MAX_TOKENS): run resident EXL3 (x4c cubins / grouped_mm) + cold MXFP4 streaming!
        try:
            from vllm.model_executor.layers.fused_moe.b12x import _run_b12x_moe_plan, _b12x_scratch_nbytes
        except Exception:
            return False
        on_apply(experts_impl, hidden_states, topk_ids, topk_weights)
        _target_out = resident_output_buf(experts_impl, output)
        _exl3_runtime().prefill(li, hidden_states, topk_ids, topk_weights, _target_out, add_to_out=False)
        S.ctx.exl3_prefill_done = True
        on_apply_end(experts_impl, hidden_states, topk_weights, output, _run_b12x_moe_plan, _b12x_scratch_nbytes)
        return True
    if T > COMPACT_MAX_TOKENS or int(topk_ids.shape[1]) != TOPK:
        return False"""

    # 9. on_apply & on_apply_end: skip MXFP4 _attach / PREFILL_WARM in EXL3 mode, and support direct on_apply->on_apply_end callers
    old_on_apply = """    li = getattr(experts_impl, "_moet_k31_layer", None)
    S.ctx.prefill = None
    if li is None:
        return topk_ids
    if not S.created:
        with S.lock:
            _create_tier_if_needed(hidden_states.device)
    if li not in S.weights:
        with S.lock:
            _attach(experts_impl, li)"""

    new_on_apply = f"""    li = getattr(experts_impl, "_moet_k31_layer", None)
    S.ctx.prefill = None
    if li is None:
        return topk_ids
    if not S.created:
        with S.lock:
            _create_tier_if_needed(hidden_states.device)
    if not EXL3_MOE_ENABLED and li not in S.weights:  # {MARKER}
        with S.lock:
            _attach(experts_impl, li)
    S.ctx.exl3_prefill_done = False"""

    old_on_apply_end = """    do_warm = (S.in_live_step and PREFILL_WARM > 0 and not DEBUG_PREFILL
               and (S.store is None or not S.store.tail)
               and hasattr(S.tier.ext, "copy_slots_d2d") and hasattr(S.tier.ext, "table_write_many")
               and S.manager._ensure_fast(S.tier))"""

    new_on_apply_end = f"""    if EXL3_MOE_ENABLED and not getattr(S.ctx, "exl3_prefill_done", False):  # {MARKER}
        _exl3_target = getattr(S.ctx, "resident_acc", None)
        _exl3_runtime().prefill(li, hidden_states, ids, topk_weights,
                                _exl3_target if _exl3_target is not None else output, add_to_out=False)
        S.ctx.exl3_prefill_done = True
    do_warm = (not EXL3_MOE_ENABLED and S.in_live_step and PREFILL_WARM > 0 and not DEBUG_PREFILL
               and (S.store is None or not S.store.tail)
               and hasattr(S.tier.ext, "copy_slots_d2d") and hasattr(S.tier.ext, "table_write_many")
               and S.manager._ensure_fast(S.tier))"""

    return [
        ("add opt-in VLLM_MOET_K31_EXL3_MOE_DIR env knobs", old_env, new_env),
        ("add EXL3 state fields to _State", old_state, new_state),
        ("wire _residents_of and EXL3 runtime helpers", old_res, new_res),
        ("wire _register(spare=0) and on_create_weights 1-row placeholder", old_create, new_create),
        ("force promotions=0 in _create_tier_if_needed", old_create_tier, new_create_tier),
        ("skip MXFP4 eager _attach & DECODE_PCIE_SPLIT in EXL3 mode", old_attach_loop, new_attach_loop),
        ("wire on_process_weights to load .exl3 GPU arenas", old_proc, new_proc),
        ("wire on_warmup for EXL3 decode scratch & x4c cubins", old_warmup, new_warmup),
        ("wire apply_compact for EXL3 decode (T<=8) & prefill (T>8)", old_apply_compact, new_apply_compact),
        ("guard _attach in on_apply for EXL3 mode", old_on_apply, new_on_apply),
        ("guard do_warm & fallback prefill in on_apply_end for EXL3 mode", old_on_apply_end, new_on_apply_end),
    ]


def install_runtime_assets(
    src_dir: Path, dst_dir: Path, check: bool, exl3_moe_so: Path | None = None
) -> list[str]:
    """Copy `k31_exl3_moe_runtime.py`, `.so` libraries, and `cubins/` next to cpu_tier."""
    actions: list[str] = []
    files_to_copy = [
        src_dir / "k31_exl3_moe_runtime.py",
        src_dir / "libk31_exl3_x4c_bridge.so",
    ]
    moe_so = exl3_moe_so if exl3_moe_so is not None else Path("/opt/moet/diagnostics/plan_m3_exl3_moe/libk31_exl3_moe_sm120.so")
    if moe_so.is_file():
        files_to_copy.append(moe_so)
    for fp in files_to_copy:
        if not fp.is_file():
            raise FileNotFoundError(f"Missing runtime asset to install: {fp}")
        dst = dst_dir / fp.name
        same = dst.is_file() and dst.read_bytes() == fp.read_bytes()
        if not same:
            if not check:
                shutil.copy2(fp, dst)
            actions.append(f"{'WOULD-COPY' if check else 'COPIED'} {fp.name} -> {dst}")
        else:
            actions.append(f"OK-SYNCED {dst}")

    cubins_src = src_dir / "cubins"
    cubins_dst = dst_dir / "cubins"
    if not cubins_src.is_dir():
        raise FileNotFoundError(f"Missing cubins dir: {cubins_src}")
    for cf in sorted(cubins_src.iterdir()):
        if not cf.is_file():
            continue
        dst = cubins_dst / cf.name
        same = dst.is_file() and dst.read_bytes() == cf.read_bytes()
        if not same:
            if not check:
                cubins_dst.mkdir(parents=True, exist_ok=True)
                shutil.copy2(cf, dst)
            actions.append(f"{'WOULD-COPY' if check else 'COPIED'} cubins/{cf.name} -> {dst}")
        else:
            actions.append(f"OK-SYNCED {dst}")
    return actions


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cpu-tier-dir", type=Path, default=DEFAULT_CPU_TIER_DIR,
                    help="Directory containing vllm_moet_k31_cpu_tier.py")
    ap.add_argument("--runtime-src-dir", type=Path, default=_THIS_DIR,
                    help="Directory containing k31_exl3_moe_runtime.py, libk31_exl3_x4c_bridge.so, cubins/")
    ap.add_argument("--exl3-moe-so", type=Path,
                    default=Path("/opt/moet/diagnostics/plan_m3_exl3_moe/libk31_exl3_moe_sm120.so"),
                    help="Optional path to compiled libk31_exl3_moe_sm120.so to bundle")
    ap.add_argument("--check", action="store_true", help="Dry-run verification of all anchors without writing")
    ap.add_argument("--patch-only", action="store_true", help="Patch vllm_moet_k31_cpu_tier.py without copying assets")
    args = ap.parse_args()

    target = args.cpu_tier_dir / "vllm_moet_k31_cpu_tier.py"
    print(f"=== patch_vllm_k31_exl3_moe ({'CHECK' if args.check else 'APPLY'}) ===", flush=True)
    changed = _apply_edits(target, edits_vllm_moet_k31_cpu_tier(), check=args.check)

    if not args.patch_only:
        acts = install_runtime_assets(args.runtime_src_dir, args.cpu_tier_dir, check=args.check, exl3_moe_so=args.exl3_moe_so)
        for a in acts:
            print(f"  [{a}]", flush=True)

    if not args.check:
        py_compile.compile(str(target), doraise=True)
        rt_py = args.cpu_tier_dir / "k31_exl3_moe_runtime.py"
        if rt_py.is_file():
            py_compile.compile(str(rt_py), doraise=True)
        print(f"[PY-COMPILE ] PASS ({target})", flush=True)

    print(f"=== DONE (modified={changed}, check={args.check}) ===", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
