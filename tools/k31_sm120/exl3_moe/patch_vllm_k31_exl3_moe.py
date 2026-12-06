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
        'EXL3_MOE_FAST_MATH = os.environ.get("VLLM_MOET_K31_EXL3_FAST_MATH", "1") != "0"\n'
        'EXL3_MOE_DYN_SLOTS = max(0, int(os.environ.get("VLLM_MOET_K31_EXL3_MOE_DYN_SLOTS", "0") or "0"))\n'
        '# [vllm-moet] k31 r14 decode-fast opt-in levers (default 0 = untouched r13/r14 baseline!)\n'
        'EXL3_DECODE_FAST = os.environ.get("VLLM_MOET_K31_EXL3_DECODE_FAST", "0") == "1"\n'
        '_EXL3_DF_DEF = "1" if EXL3_DECODE_FAST else "0"\n'
        'EXL3_DECODE_STREAMS = os.environ.get("VLLM_MOET_K31_EXL3_DECODE_STREAMS", _EXL3_DF_DEF) == "1"\n'
        'EXL3_DECODE_UNIFIED = os.environ.get("VLLM_MOET_K31_EXL3_DECODE_UNIFIED", _EXL3_DF_DEF) == "1"\n'
        'EXL3_DECODE_FUSED_REDUCE = os.environ.get("VLLM_MOET_K31_EXL3_DECODE_FUSED_REDUCE", _EXL3_DF_DEF) == "1"'
    )

    # 1b. _LayerCfg: record separate exl3_ids & dyn_init_ids for hybrid EXL3 + dynamic EWMA MXFP4 mode
    old_layer_cfg = """    def __init__(self, li: int, name: str, model_layer: int, E: int, residents: list, spare: int):
        self.li, self.name, self.model_layer, self.E = li, name, model_layer, E
        self.residents = residents
        self.R = len(residents) + spare
        self.slot_of = {e: s for s, e in enumerate(residents)}"""
    new_layer_cfg = """    def __init__(self, li: int, name: str, model_layer: int, E: int, residents: list, spare: int,
                 exl3_ids: list | None = None, dyn_init_ids: list | None = None):
        self.li, self.name, self.model_layer, self.E = li, name, model_layer, E
        self.residents = residents
        self.R = len(residents) + spare
        self.slot_of = {e: s for s, e in enumerate(residents)}
        self.exl3_ids = list(residents) if exl3_ids is None else list(exl3_ids)
        self.dyn_init_ids = [] if dyn_init_ids is None else list(dyn_init_ids)"""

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
        self.exl3_quant_bufs: dict = {{}}             # T -> (a_values, a_scales, a_mma) for CUDA-graph publish
        self.exl3_stream = None                     # dedicated side stream for concurrent EXL3 decode (L1)
        self.exl3_ready_ev: list = []               # per-layer fork events (used when pcie_split=0)
        self.exl3_done_ev: list = []                # per-layer join events for S.exl3_stream
        self.pcie_overlay_proj = None               # disjoint [128, 2*I] bf16 scratch for pcie_stream overlay
        self.pcie_overlay_inter = None              # disjoint intermediate scratch for pcie_stream overlay"""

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

    # 4. _register & on_create_weights: hybrid [0..D-1] dynamic EWMA MXFP4 + [D..D+N_exl3-1] static EXL3 (or 1-row placeholder when D==0)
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

    new_create = f"""    if EXL3_MOE_ENABLED:
        from k31_exl3_moe_runtime import K31Exl3MoEArenaLoader
        hdr = K31Exl3MoEArenaLoader.inspect_layer_header(EXL3_MOE_DIR, _rank(), ml)
        exl3_ids = [int(e) for e in hdr["resident_ids"] if int(e) < E]
        if EXL3_MOE_DYN_SLOTS > 0:
            exl3_set = set(exl3_ids)
            orig_res = [int(e) for e in hdr.get("orig_resident_ids", exl3_ids) if int(e) < E]
            dyn_cands = [e for e in orig_res if e not in exl3_set]
            if len(dyn_cands) < EXL3_MOE_DYN_SLOTS:
                seen = exl3_set | set(dyn_cands)
                dyn_cands.extend(e for e in range(E) if e not in seen)
            dyn_init = dyn_cands[:EXL3_MOE_DYN_SLOTS]
            # Dynamic EWMA MXFP4 slots occupy [0..D-1], static non-evictable EXL3 occupy [D..D+N_exl3-1]
            cfg = _LayerCfg(
                li, getattr(layer, "layer_name", f"layer{{li}}"), ml, E,
                dyn_init + exl3_ids, 0, exl3_ids=exl3_ids, dyn_init_ids=dyn_init,
            )
        else:
            cfg = _LayerCfg(
                li, getattr(layer, "layer_name", f"layer{{li}}"), ml, E,
                exl3_ids, 0, exl3_ids=exl3_ids, dyn_init_ids=[],
            )
    else:
        cfg = _LayerCfg(li, getattr(layer, "layer_name", f"layer{{li}}"), ml, E, _residents_of(ml, E), SPARE)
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
    if EXL3_MOE_ENABLED:  # {MARKER} (+ optional dynamic EWMA MXFP4 slots)
        layer._map_global_expert_id_to_local_expert_id = lambda _eid: -1
        if EXL3_MOE_DYN_SLOTS > 0:
            _log(f"layer {{cfg.name}} -> EXL3+EWMA hybrid layer {{cfg.li}}: {{len(cfg.exl3_ids)}} static EXL3 + "
                 f"{{EXL3_MOE_DYN_SLOTS}} dynamic EWMA MXFP4 slots from {{EXL3_MOE_DIR}} (MAX_PROMOTIONS={{MAX_PROMOTIONS}})")
            return EXL3_MOE_DYN_SLOTS
        _log(f"layer {{cfg.name}} -> EXL3 hybrid layer {{cfg.li}}: {{len(cfg.exl3_ids)}} resident EXL3 experts "
             f"from {{EXL3_MOE_DIR}} (1-row MXFP4 placeholder, MAX_PROMOTIONS=0)")
        return 1
    if not STORE:
        return num_experts   # dummy mode: every expert is loaded, the subset is picked at process_weights time
    layer._map_global_expert_id_to_local_expert_id = _slot_mapper(cfg)
    _log(f"layer {{cfg.name}} -> hybrid layer {{cfg.li}}: parameters for {{cfg.R}} slots ({{len(cfg.residents)}} resident experts of "
         f"{{num_experts}} + {{SPARE}} spare); the loader skips the rest")
    return cfg.R"""

    # 4b. _ensure_store & _fill_residents_from_store: skip static EXL3 in RAM store (saves ~550 GiB RAM!) & bound fill to w13.shape[0]
    old_store_mask = """    if STORE_MODE != "all":
        for c in S.layers:
            mask[c.li, c.residents if STORE_PINNED == "" else c.residents[:int(STORE_PINNED)]] = 0"""
    new_store_mask = """    if STORE_MODE != "all":
        for c in S.layers:
            if EXL3_MOE_ENABLED:
                # Static EXL3 experts never leave GPU; ALL non-EXL3 experts (incl. dynamic MXFP4 slots) stay in RAM store!
                mask[c.li, c.exl3_ids] = 0
            else:
                mask[c.li, c.residents if STORE_PINNED == "" else c.residents[:int(STORE_PINNED)]] = 0"""

    old_fill_loop = """        for s, e in enumerate(cfg.residents):"""
    new_fill_loop = """        for s, e in enumerate(cfg.residents[:int(w13.shape[0])]):"""

    # 5. _create_tier_if_needed: enable promotions when D>0, eager _attach when D>0, keep DECODE_PCIE_SPLIT active in EXL3 mode!
    old_create_tier = """    promotions = MAX_PROMOTIONS"""
    new_create_tier = f"""    promotions = MAX_PROMOTIONS if (not EXL3_MOE_ENABLED or EXL3_MOE_DYN_SLOTS > 0) else 0  # {MARKER} (+ hybrid EWMA)"""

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
    if not EXL3_MOE_ENABLED or EXL3_MOE_DYN_SLOTS > 0:  # {MARKER}: attach dynamic MXFP4 pools when enabled
        for li_a, impl_a in list(S.impls.items()):
            if li_a not in S.weights and hasattr(impl_a, "_prepared"):
                try:
                    if impl_a._prepared() is not None:
                        _attach(impl_a, li_a)
                except Exception:
                    pass
    if EXL3_MOE_ENABLED:
        S.exl3_cpu_route = torch.zeros((COMPACT_MAX_TOKENS * TOPK, HID), dtype=torch.bfloat16, device=device)
        S.exl3_cpu_out = torch.empty((COMPACT_MAX_TOKENS, HID), dtype=torch.bfloat16, device=device)
        if EXL3_DECODE_STREAMS and device.type == 'cuda':
            S.exl3_stream = torch.cuda.Stream(device=device)
            S.exl3_ready_ev = [torch.cuda.Event() for _ in range(n_layers)]
            S.exl3_done_ev = [torch.cuda.Event() for _ in range(n_layers)]
        _exl3_info = _exl3_runtime().warmup(device, max_decode_tokens=COMPACT_MAX_TOKENS)
        _log(
            f"EXL3 MoE runtime ready: {{_exl3_runtime().summary()}} | dyn_mxfp4_slots={{EXL3_MOE_DYN_SLOTS}} | "
            f"decode_fast=(streams={{EXL3_DECODE_STREAMS}},unified={{EXL3_DECODE_UNIFIED}},fused_reduce={{EXL3_DECODE_FUSED_REDUCE}}) | "
            f"warmup={{_exl3_info}}"
        )
    if S.compact is None:   # the b12x warmup may have created it already (and compiled its kernels)
        S.compact = _Compact(device)
    if EXL3_MOE_ENABLED and EXL3_DECODE_STREAMS and device.type == 'cuda' and S.I > 0:
        _ovl_lay = S.compact.CM._layout(COMPACT_MAX_TOKENS, TOPK, HID, S.I)
        S.pcie_overlay_proj = torch.empty((COMPACT_MAX_TOKENS * TOPK, 2 * S.I), dtype=torch.bfloat16, device=device)
        S.pcie_overlay_inter = torch.empty((_ovl_lay['intermediate'][1],), dtype=torch.uint8, device=device)
    if (DECODE_PCIE_SPLIT and store_uva_mapped and S.layout is not None and SCRATCH_SLOTS > 0
            and not tail and device.type == 'cuda' and hasattr(ext, 'publish_split')):"""

    # 6. on_process_weights: load .exl3 arenas + optional D dynamic MXFP4 rows + mark static EXL3 non-evictable in ResidentPool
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

    new_proc = f"""    if EXL3_MOE_ENABLED:  # {MARKER}: load 16B-aligned .exl3 arenas -> GPU ptab + k_map (+ optional dynamic MXFP4 slots)
        if STORE:
            _ensure_store()
            if li >= S.store.n_layers:
                raise RuntimeError(f"layer {{cfg.name}} was registered after the store was loaded for {{S.store.n_layers}} layers")
            how = f"EXL3 GPU arenas ({{EXL3_MOE_DIR}}) + cold MXFP4 store"
        else:
            how = f"EXL3 GPU arenas ({{EXL3_MOE_DIR}})"
        _st_exl3 = _exl3_runtime().load_layer(li, cfg.model_layer, rank=_rank(), device=w13.device)
        if set(_st_exl3.resident_ids) != set(cfg.exl3_ids):
            raise RuntimeError(f"layer {{cfg.name}}: EXL3 arena resident set mismatch ({{len(_st_exl3.resident_ids)}} vs {{len(cfg.exl3_ids)}})")
        residents = cfg.residents
        if EXL3_MOE_DYN_SLOTS > 0:
            if int(w13.shape[0]) != EXL3_MOE_DYN_SLOTS:
                raise RuntimeError(f"layer {{cfg.name}}: {{w13.shape[0]}} dynamic MXFP4 rows loaded, {{EXL3_MOE_DYN_SLOTS}} expected")
            if STORE:
                secs = _fill_residents_from_store(cfg, w13, w2, w13_scale, w2_scale)
                how += f" + {{EXL3_MOE_DYN_SLOTS}} dynamic EWMA MXFP4 slots ({{secs:.1f}} s)"
            for packed in (w13, w2):
                mag = packed & 0x77
                nonzero = (mag | (mag >> 1) | (mag >> 2)) & 0x11
                packed.bitwise_and_(0x77 | (nonzero << 3))
            sub = (w13, w2, w13_scale, w2_scale)
        else:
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

    old_pool_init = """    pool = ResidentPool(li, E, cfg.R, w13.device, S.rec, record_ok=lambda e, _li=li: _has_record(_li, e))"""
    new_pool_init = """    if EXL3_MOE_ENABLED:
        _exl3_pinned = frozenset(cfg.exl3_ids)
        _rec_ok = lambda e, _li=li, _ex=_exl3_pinned: (e not in _ex) and _has_record(_li, e)
    else:
        _rec_ok = lambda e, _li=li: _has_record(_li, e)
    pool = ResidentPool(li, E, cfg.R, w13.device, S.rec, record_ok=_rec_ok)"""

    old_attach_fn = """    W = _Weights(b12x_impl._w4a8_prepared_dict(rep), S.pools[li].R)
    S.pools[li].attach(W.w13, W.w13s, W.w2, W.w2s)
    S.weights[li] = W"""
    new_attach_fn = """    rows = EXL3_MOE_DYN_SLOTS if (EXL3_MOE_ENABLED and EXL3_MOE_DYN_SLOTS > 0) else S.pools[li].R
    W = _Weights(b12x_impl._w4a8_prepared_dict(rep), rows)
    if EXL3_MOE_ENABLED and EXL3_MOE_DYN_SLOTS > 0:
        S.pools[li].pool = dict(
            w13=W.w13.view(rows, -1), w13s=W.w13s.view(rows, -1),
            w2=W.w2.view(rows, -1), w2s=W.w2s.view(rows, -1),
        )
    else:
        S.pools[li].attach(W.w13, W.w13s, W.w2, W.w2s)
    S.weights[li] = W"""

    # 7. on_warmup: prepare EXL3 decode workspace, optional dynamic MXFP4 pool, DECODE_PCIE_SPLIT scratch, & x4c cubins BEFORE capture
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

    new_warmup = f"""    if EXL3_MOE_ENABLED:  # {MARKER}: warm EXL3 (+ optional dynamic MXFP4 & DECODE_PCIE_SPLIT) BEFORE capture
        dev_w = S.pools[li].slot_table.device
        if EXL3_MOE_DYN_SLOTS > 0 and li not in S.weights:
            with S.lock:
                _attach(experts_impl, li)
        if S.compact is None:
            S.compact = _Compact(dev_w)
        done = []
        for T in sorted({{int(c) for c in token_counts if 0 < int(c) <= COMPACT_MAX_TOKENS}}):
            if EXL3_MOE_DYN_SLOTS > 0:
                S.compact.prepare(T, S.weights[li])
            else:
                _exl3_quant_bufs(S.compact, T, dev_w)
                if S.compact.topk_sum is None:
                    S.compact.topk_sum = S.compact._sum_compile(
                        m=T, topk=TOPK, hidden_size=HID, element_dtype="bf16",
                        route_ids_dtype=torch.int32, float32_output=False,
                    )
            done.append(T)
        if DECODE_PCIE_SPLIT and SCRATCH_SLOTS > 0 and S.I > 0 and S.rec > 0:
            sc_w = _scratch_pool(experts_impl, li, dev_w)
            for T_w in done:
                S.compact.prepare(T_w, sc_w.weights_bufs[0])
        _exl3_runtime().warmup(dev_w, max_decode_tokens=COMPACT_MAX_TOKENS)
        if EXL3_MOE_DYN_SLOTS > 0 and WARM_ALL_TILES:
            _warm_dynamic_all_tiles(experts_impl, layer, li, token_counts)
        _log(
            f"EXL3 MoE warmed up for decode token counts {{done}} (layer {{li}}, "
            f"{{len(S.layers[li].exl3_ids)}} EXL3 + {{EXL3_MOE_DYN_SLOTS}} dyn MXFP4, pcie_split={{DECODE_PCIE_SPLIT}})"
        )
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

    # 7b. _Compact.launch & launch_overlay: optional max_ctas, zero_pad, and disjoint scratch/ctrl for concurrent pcie_stream
    old_compact_launch = """    def launch(self, T: int, x: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor, W: _Weights, quantize=None) -> torch.Tensor:
        \"\"\"-> the route rows [T * 16, 3584] bf16 (a view of the workspace). `quantize` replaces the rows quant (the
        hybrid's: the same quant, then the publish kernel, which also writes `ids`).\"\"\"
        ones = self._ones[W.rows]
        if self._fused_moe is not None and S.I == 384 and W.rows <= getattr(self._fused_moe, 'max_experts', 1024):
            return self._fused_moe.launch(
                self.CM, self.scratch[T], T, x, ids, weights, W, ones, self.one, FAST_MATH, quantize)
        kw = {} if quantize is None else {"_prepared_quantize": quantize}
        return self.CM.launch_w4a8_compact_micro(
            scratch=self.scratch[T], a=x, topk_ids=ids, topk_weights=weights, w13=W.w13, w13_scales=W.w13s, w2=W.w2,
            w2_scales=W.w2s, alpha1=ones, alpha2=ones, input_scale=self.one, down_scale=self.one, max_tokens=T,
            num_topk=TOPK, swiglu_limit=None, fast_math=FAST_MATH, activation="situ", **kw)

    def launch_overlay(self, T: int, x: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor,
                       W: _Weights, pcie_route_buf: torch.Tensor) -> torch.Tensor:
        \"\"\"Run PCIe-split overlay MoE on sc.weights_bufs[0] reusing already-quantized a_values/a_scales.\"\"\"
        ones = self._ones[W.rows]
        if self._fused_moe is not None and S.I == 384 and W.rows <= getattr(self._fused_moe, 'max_experts', 1024):
            layout = self.CM._layout(T, TOPK, HID, 384)
            scr = self.scratch[T]
            def _reg(name, dtype, shape):
                o, sz = layout[name]
                return scr[o:o + sz].view(dtype).view(*shape)
            a_val = _reg('a_values', torch.uint8, (T, HID))
            a_sf = _reg('a_scales', torch.uint8, (T, HID // 32))
            proj = _reg('projections', torch.bfloat16, (T * TOPK, 2 * 384))
            inter = _reg('intermediate', torch.uint8, (layout['intermediate'][1],))
            out = pcie_route_buf[:T * TOPK]
            self._fused_moe.ext.moe_fused_k31(
                a_val, a_sf, W.w13, W.w13s, proj, inter, W.w2, W.w2s,
                ids.reshape(-1), weights.reshape(-1), ones, self.one, ones, self.one,
                out, self._fused_moe.ctrl, T * TOPK, TOPK, T * TOPK,
                self._fused_moe.ctas_per_sm, self._fused_moe.pf_depth, bool(FAST_MATH), 1024,
            )
            return out"""

    new_compact_launch = """    def launch(self, T: int, x: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor, W: _Weights, quantize=None,
               max_ctas: int = 0, zero_pad: bool = True) -> torch.Tensor:
        \"\"\"-> the route rows [T * 16, 3584] bf16 (a view of the workspace). `quantize` replaces the rows quant (the
        hybrid's: the same quant, then the publish kernel, which also writes `ids`).\"\"\"
        ones = self._ones[W.rows]
        if self._fused_moe is not None and S.I == 384 and W.rows <= getattr(self._fused_moe, 'max_experts', 1024):
            if (max_ctas > 0 or not zero_pad) and getattr(self._fused_moe, 'supports_fast_args', False):
                return self._fused_moe.launch(
                    self.CM, self.scratch[T], T, x, ids, weights, W, ones, self.one, FAST_MATH, quantize,
                    max_ctas=max_ctas, zero_pad=zero_pad)
            return self._fused_moe.launch(
                self.CM, self.scratch[T], T, x, ids, weights, W, ones, self.one, FAST_MATH, quantize)
        kw = {} if quantize is None else {"_prepared_quantize": quantize}
        return self.CM.launch_w4a8_compact_micro(
            scratch=self.scratch[T], a=x, topk_ids=ids, topk_weights=weights, w13=W.w13, w13_scales=W.w13s, w2=W.w2,
            w2_scales=W.w2s, alpha1=ones, alpha2=ones, input_scale=self.one, down_scale=self.one, max_tokens=T,
            num_topk=TOPK, swiglu_limit=None, fast_math=FAST_MATH, activation="situ", **kw)

    def launch_overlay(self, T: int, x: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor,
                       W: _Weights, pcie_route_buf: torch.Tensor,
                       max_ctas: int = 0, zero_pad: bool = True,
                       proj_buf: torch.Tensor | None = None, inter_buf: torch.Tensor | None = None,
                       ctrl_buf: torch.Tensor | None = None) -> torch.Tensor:
        \"\"\"Run PCIe-split overlay MoE on sc.weights_bufs[0] reusing already-quantized a_values/a_scales.\"\"\"
        ones = self._ones[W.rows]
        if self._fused_moe is not None and S.I == 384 and W.rows <= getattr(self._fused_moe, 'max_experts', 1024):
            layout = self.CM._layout(T, TOPK, HID, 384)
            scr = self.scratch[T]
            def _reg(name, dtype, shape):
                o, sz = layout[name]
                return scr[o:o + sz].view(dtype).view(*shape)
            a_val = _reg('a_values', torch.uint8, (T, HID))
            a_sf = _reg('a_scales', torch.uint8, (T, HID // 32))
            proj = proj_buf[:T * TOPK] if proj_buf is not None else _reg('projections', torch.bfloat16, (T * TOPK, 2 * 384))
            inter = inter_buf[:layout['intermediate'][1]] if inter_buf is not None else _reg('intermediate', torch.uint8, (layout['intermediate'][1],))
            ctrl = ctrl_buf if ctrl_buf is not None else self._fused_moe.ctrl
            out = pcie_route_buf[:T * TOPK]
            if getattr(self._fused_moe, 'supports_fast_args', False):
                self._fused_moe.ext.moe_fused_k31(
                    a_val, a_sf, W.w13, W.w13s, proj, inter, W.w2, W.w2s,
                    ids.reshape(-1), weights.reshape(-1), ones, self.one, ones, self.one,
                    out, ctrl, T * TOPK, TOPK, T * TOPK,
                    self._fused_moe.ctas_per_sm, self._fused_moe.pf_depth, bool(FAST_MATH), 1024,
                    bool(getattr(self._fused_moe, 'l2_evict_first', True)), int(max_ctas), bool(zero_pad),
                )
            else:
                self._fused_moe.ext.moe_fused_k31(
                    a_val, a_sf, W.w13, W.w13s, proj, inter, W.w2, W.w2s,
                    ids.reshape(-1), weights.reshape(-1), ones, self.one, ones, self.one,
                    out, ctrl, T * TOPK, TOPK, T * TOPK,
                    self._fused_moe.ctas_per_sm, self._fused_moe.pf_depth, bool(FAST_MATH), 1024,
                )
            return out"""

    # 8. apply_compact: CUDA-graph-safe EXL3 (+ optional dynamic MXFP4 + DECODE_PCIE_SPLIT + r14 decode-fast L1/L2/L3/L4)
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
    if EXL3_MOE_ENABLED:  # {MARKER}: opt-in EXL3 (+ optional dynamic EWMA MXFP4 + DECODE_PCIE_SPLIT + decode-fast)
        if not S.created:
            with S.lock:
                _create_tier_if_needed(hidden_states.device)
        if T <= COMPACT_MAX_TOKENS and int(topk_ids.shape[1]) == TOPK:
            C, P = S.compact, S.pools[li]
            if EXL3_MOE_DYN_SLOTS > 0 and li not in S.weights:
                with S.lock:
                    _attach(experts_impl, li)
            W_dyn = S.weights[li] if EXL3_MOE_DYN_SLOTS > 0 else None
            if W_dyn is not None:
                C.prepare(T, W_dyn)
            else:
                a_val, a_sf, a_mma = _exl3_quant_bufs(C, T, hidden_states.device)
                if C.topk_sum is None:
                    C.topk_sum = C._sum_compile(
                        m=T, topk=TOPK, hidden_size=HID, element_dtype="bf16",
                        route_ids_dtype=torch.int32, float32_output=False,
                    )
            use_pcie_split = bool(S.pcie_split_ready and S.scratch is not None and not TAIL_SKIP_ACTIVE)
            use_streams = bool(EXL3_DECODE_STREAMS and S.exl3_stream is not None)
            use_unified = bool(EXL3_DECODE_UNIFIED)
            use_fused_reduce = bool(
                EXL3_DECODE_FUSED_REDUCE
                and hasattr(S.tier, "wait_inject_split_reduce_add")
                and (W_dyn is None or C._fused_moe is not None)
            )
            dyn_max_ctas = int(getattr(C._fused_moe, "dyn_max_ctas", 0)) if (use_streams and C._fused_moe is not None) else 0
            ovl_max_ctas = int(getattr(C._fused_moe, "overlay_max_ctas", 0)) if (use_streams and C._fused_moe is not None) else 0
            ovl_on_pcie = bool(
                use_streams and use_pcie_split and C._fused_moe is not None
                and S.pcie_overlay_proj is not None and S.pcie_overlay_inter is not None
                and getattr(C._fused_moe, "ctrl_overlay", None) is not None
            )
            if T not in S.seen_compact:
                S.seen_compact.add(T)
                _log(
                    f"EXL3 decode path with {{T}} tokens, layer {{li}} (CUDA-graph safe, "
                    f"dyn_mxfp4={{EXL3_MOE_DYN_SLOTS}}, pcie_split={{use_pcie_split}}, "
                    f"streams={{use_streams}}, unified={{use_unified}}, fused_reduce={{use_fused_reduce}}, "
                    f"ovl_on_pcie={{ovl_on_pcie}}, dyn_ctas={{dyn_max_ctas}}, ovl_ctas={{ovl_max_ctas}})"
                )
            if li == 0:
                S.tier.step_begin()
            prof = S.prof if S.prof is not None and S.prof.on else None
            if prof is not None:
                prof.note_tokens(T)
                prof.enter("k31: exl3 decode quant + publish + gpu moe")
            remapped = S.remapped[li][: T * TOPK].view(T, TOPK)
            cstream = torch.cuda.current_stream()
            pcie_route_ref = [None]
            if use_pcie_split:
                sc = S.scratch
                split_max = min(DECODE_PCIE_SPLIT_MAX, int(sc.n))
                C.prepare(T, sc.weights_bufs[0])
                pcie_remapped = S.pcie_remapped[li][: T * TOPK].view(T, TOPK)
                plan = S.split_plans[li]

                def _exl3_q_and_pub(a, values, scale_rows, scale_mma):
                    C.quantize_rows(a, values, scale_rows, scale_mma, expected_m=T)
                    S.tier.publish_split(
                        li, topk_ids, topk_weights, P.slot_table, S.record_dev_ptrs[li],
                        values, scale_rows, T, remapped, pcie_remapped, plan,
                        DECODE_PCIE_SPLIT_MIN_MISS, split_max, DECODE_PCIE_SPLIT_NUM,
                        DECODE_PCIE_SPLIT_DEN, DECODE_PCIE_SPLIT_PRIO,
                    )
                    if W_dyn is not None and C._fused_moe is None:
                        remapped.masked_fill_(remapped >= EXL3_MOE_DYN_SLOTS, -1)
                    S.pcie_ready_ev[li].record(cstream)
                    with torch.cuda.stream(S.pcie_stream):
                        S.pcie_stream.wait_event(S.pcie_ready_ev[li])
                        S.tier.stage_and_repack_split(
                            plan, sc.staging_bufs[0], S.layout, sc.pool_bufs[0],
                            split_max, DECODE_PCIE_SPLIT_CTAS,
                        )
                        if ovl_on_pcie:
                            pcie_route_ref[0] = C.launch_overlay(
                                T, hidden_states, pcie_remapped, topk_weights, sc.weights_bufs[0], S.pcie_route,
                                max_ctas=ovl_max_ctas, zero_pad=False,
                                proj_buf=S.pcie_overlay_proj, inter_buf=S.pcie_overlay_inter,
                                ctrl_buf=C._fused_moe.ctrl_overlay,
                            )
                        S.pcie_done_ev[li].record(S.pcie_stream)
                    if use_streams:
                        with torch.cuda.stream(S.exl3_stream):
                            S.exl3_stream.wait_event(S.pcie_ready_ev[li])
                            _exl3_runtime().decode(
                                li, hidden_states, topk_ids, topk_weights, output,
                                add_to_out=False, use_unified=use_unified,
                            )
                            S.exl3_done_ev[li].record(S.exl3_stream)
            else:
                def _exl3_q_and_pub(a, values, scale_rows, scale_mma):
                    C.quantize_rows(a, values, scale_rows, scale_mma, expected_m=T)
                    S.tier.publish(li, topk_ids, topk_weights, P.slot_table, values, scale_rows, T, remapped)
                    if W_dyn is not None and C._fused_moe is None:
                        remapped.masked_fill_(remapped >= EXL3_MOE_DYN_SLOTS, -1)
                    if use_streams:
                        S.exl3_ready_ev[li].record(cstream)
                        with torch.cuda.stream(S.exl3_stream):
                            S.exl3_stream.wait_event(S.exl3_ready_ev[li])
                            _exl3_runtime().decode(
                                li, hidden_states, topk_ids, topk_weights, output,
                                add_to_out=False, use_unified=use_unified,
                            )
                            S.exl3_done_ev[li].record(S.exl3_stream)

            if W_dyn is not None:
                route = C.launch(
                    T, hidden_states, remapped, topk_weights, W_dyn, _exl3_q_and_pub,
                    max_ctas=dyn_max_ctas, zero_pad=(not use_fused_reduce),
                )
            else:
                _exl3_q_and_pub(hidden_states, a_val, a_sf, a_mma)
                route = S.exl3_cpu_route[: T * TOPK]
                if not use_fused_reduce:
                    route.zero_()

            if not use_streams:
                _exl3_runtime().decode(
                    li, hidden_states, topk_ids, topk_weights, output,
                    add_to_out=False, use_unified=use_unified,
                )
            if use_pcie_split:
                cstream.wait_event(S.pcie_done_ev[li])
                if pcie_route_ref[0] is None:
                    pcie_route_ref[0] = C.launch_overlay(
                        T, hidden_states, pcie_remapped, topk_weights, sc.weights_bufs[0], S.pcie_route,
                        max_ctas=ovl_max_ctas, zero_pad=(not (use_fused_reduce or EXL3_DECODE_STREAMS)),
                    )
            if use_streams:
                cstream.wait_event(S.exl3_done_ev[li])
            if prof is not None:
                prof.exit()
                prof.enter("k31: exl3 decode wait + inject + reduce")
            if use_fused_reduce:
                S.tier.wait_inject_split_reduce_add(
                    li, output, route, remapped, EXL3_MOE_DYN_SLOTS, T,
                    pcie_route_ref[0] if use_pcie_split else None,
                    pcie_remapped if use_pcie_split else None,
                    plan if use_pcie_split else None,
                )
            else:
                if use_pcie_split:
                    S.tier.wait_inject_split(li, route, pcie_route_ref[0], pcie_remapped, plan, T * TOPK)
                else:
                    S.tier.wait_inject(li, route)
                cpu_out = S.exl3_cpu_out[:T]
                C.reduce(route, cpu_out, T, topk_ids)
                output.add_(cpu_out)
            if prof is not None:
                prof.exit()
            return True
        if EXL3_MOE_DYN_SLOTS > 0:
            # Hybrid prefill (T > 8): run b12x on dynamic MXFP4 [0..D-1], then add EXL3 x4c + stream cold + PREFILL_WARM in on_apply_end
            return False
        # Pure static EXL3 prefill (T > COMPACT_MAX_TOKENS, D == 0): run resident EXL3 (x4c cubins / grouped_mm) + cold MXFP4 streaming!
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

    # 9. on_apply & on_apply_end: mask EXL3 slots (>= D) for dynamic b12x prefill, add EXL3 x4c, and enable D2D PREFILL_WARM when D>0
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
    S.ctx.resident_acc = None
    if li is None:
        return topk_ids
    if not S.created:
        with S.lock:
            _create_tier_if_needed(hidden_states.device)
    if (not EXL3_MOE_ENABLED or EXL3_MOE_DYN_SLOTS > 0) and li not in S.weights:  # {MARKER}
        with S.lock:
            _attach(experts_impl, li)
    S.ctx.exl3_prefill_done = False"""

    old_on_apply_ret = """            S.ctx.pf_cpu_d2h = True
        return remapped
    return torch.where(topk_ids >= 0, table[topk_ids.clamp(min=0).long()], topk_ids.new_full((), -1)).contiguous()"""

    new_on_apply_ret = """            S.ctx.pf_cpu_d2h = True
        if EXL3_MOE_ENABLED and EXL3_MOE_DYN_SLOTS > 0:
            remapped.masked_fill_(remapped >= EXL3_MOE_DYN_SLOTS, -1)
        return remapped
    out_r = torch.where(topk_ids >= 0, table[topk_ids.clamp(min=0).long()], topk_ids.new_full((), -1)).contiguous()
    if EXL3_MOE_ENABLED and EXL3_MOE_DYN_SLOTS > 0:
        out_r.masked_fill_(out_r >= EXL3_MOE_DYN_SLOTS, -1)
    return out_r"""

    old_on_apply_end = """    do_warm = (S.in_live_step and PREFILL_WARM > 0 and not DEBUG_PREFILL
               and (S.store is None or not S.store.tail)
               and hasattr(S.tier.ext, "copy_slots_d2d") and hasattr(S.tier.ext, "table_write_many")
               and S.manager._ensure_fast(S.tier))
    fast_plan = bool(getattr(S.ctx, "prefill_fast", False))
    S.ctx.prefill_fast = False
    w_victims: list = []
    w_experts: list = []
    w_slots: list = []
    warm_map: dict = {}
    valid = None
    if fast_plan:
        # Wait ONLY on hist_ev recorded BEFORE resident MoE -> CPU plans & starts Round 0+1 H2D
        # while the GPU is still executing the 10-15 ms resident b12x MoE on cstream!
        sc.hist_ev.synchronize()
        raw = sc.counts_host.numpy()
        missing = np.nonzero(raw < 0)[0].tolist()
        if do_warm:
            pc = np.abs(raw).astype(np.int32, copy=False)
            plan_w = S.manager.prefill_warm_plan(S.tier, li, pc, PREFILL_WARM)
            if plan_w is not None and plan_w[1]:
                w_victims, w_experts, w_slots = plan_w
                warm_map = {int(e): int(s) for e, s in zip(w_experts, w_slots)}
    elif do_warm:
        valid = ids >= 0
        pc = torch.bincount(ids[valid].long(), minlength=S.E).cpu().numpy().astype(np.int32)
        snap = S.manager.policy_snapshot(li)
        missing = np.nonzero((pc > 0) & (snap < 0))[0].tolist()
        plan_w = S.manager.prefill_warm_plan(S.tier, li, pc, PREFILL_WARM)"""

    new_on_apply_end = f"""    if EXL3_MOE_ENABLED and not getattr(S.ctx, "exl3_prefill_done", False):  # {MARKER}
        _exl3_target = getattr(S.ctx, "resident_acc", None)
        _exl3_runtime().prefill(li, hidden_states, ids, topk_weights,
                                _exl3_target if _exl3_target is not None else output,
                                add_to_out=(EXL3_MOE_DYN_SLOTS > 0))
        S.ctx.exl3_prefill_done = True
    _eff_prefill_warm = min(PREFILL_WARM, EXL3_MOE_DYN_SLOTS) if (EXL3_MOE_ENABLED and EXL3_MOE_DYN_SLOTS > 0) else PREFILL_WARM
    do_warm = ((not EXL3_MOE_ENABLED or EXL3_MOE_DYN_SLOTS > 0) and S.in_live_step and _eff_prefill_warm > 0 and not DEBUG_PREFILL
               and (S.store is None or not S.store.tail)
               and hasattr(S.tier.ext, "copy_slots_d2d") and hasattr(S.tier.ext, "table_write_many")
               and S.manager._ensure_fast(S.tier))
    fast_plan = bool(getattr(S.ctx, "prefill_fast", False))
    S.ctx.prefill_fast = False
    w_victims: list = []
    w_experts: list = []
    w_slots: list = []
    warm_map: dict = {{}}
    valid = None
    if fast_plan:
        # Wait ONLY on hist_ev recorded BEFORE resident MoE -> CPU plans & starts Round 0+1 H2D
        # while the GPU is still executing the 10-15 ms resident b12x MoE on cstream!
        sc.hist_ev.synchronize()
        raw = sc.counts_host.numpy()
        missing = np.nonzero(raw < 0)[0].tolist()
        if do_warm:
            pc = np.abs(raw).astype(np.int32, copy=False)
            plan_w = S.manager.prefill_warm_plan(S.tier, li, pc, _eff_prefill_warm)
            if plan_w is not None and plan_w[1]:
                w_victims, w_experts, w_slots = plan_w
                warm_map = {{int(e): int(s) for e, s in zip(w_experts, w_slots)}}
    elif do_warm:
        valid = ids >= 0
        pc = torch.bincount(ids[valid].long(), minlength=S.E).cpu().numpy().astype(np.int32)
        snap = S.manager.policy_snapshot(li)
        missing = np.nonzero((pc > 0) & (snap < 0))[0].tolist()
        plan_w = S.manager.prefill_warm_plan(S.tier, li, pc, _eff_prefill_warm)"""

    return [
        ("add opt-in VLLM_MOET_K31_EXL3_MOE_DIR & EXL3_MOE_DYN_SLOTS env knobs", old_env, new_env),
        ("record exl3_ids & dyn_init_ids in _LayerCfg", old_layer_cfg, new_layer_cfg),
        ("add EXL3 state fields to _State", old_state, new_state),
        ("wire _residents_of and EXL3 runtime helpers", old_res, new_res),
        ("wire _register and on_create_weights for static EXL3 + optional dynamic EWMA MXFP4", old_create, new_create),
        ("skip static EXL3 experts in RAM store mask", old_store_mask, new_store_mask),
        ("bound _fill_residents_from_store to w13 rows", old_fill_loop, new_fill_loop),
        ("enable promotions in _create_tier_if_needed when D>0", old_create_tier, new_create_tier),
        ("wire eager _attach (D>0), EXL3 runtime warmup, and DECODE_PCIE_SPLIT in EXL3 mode", old_attach_loop, new_attach_loop),
        ("wire on_process_weights to load .exl3 arenas + optional D dynamic MXFP4 rows", old_proc, new_proc),
        ("mark static EXL3 non-evictable in ResidentPool", old_pool_init, new_pool_init),
        ("attach D-row dynamic MXFP4 pool in _attach", old_attach_fn, new_attach_fn),
        ("wire on_warmup for EXL3 + dynamic MXFP4 + DECODE_PCIE_SPLIT + x4c cubins", old_warmup, new_warmup),
        ("add optional max_ctas/zero_pad/disjoint scratch to _Compact.launch & launch_overlay", old_compact_launch, new_compact_launch),
        ("wire apply_compact for EXL3 + dynamic MXFP4 + DECODE_PCIE_SPLIT decode & prefill", old_apply_compact, new_apply_compact),
        ("guard _attach and reset resident_acc in on_apply", old_on_apply, new_on_apply),
        ("mask EXL3 slots (>= D) on on_apply return for dynamic b12x prefill", old_on_apply_ret, new_on_apply_ret),
        ("wire add_to_out EXL3 prefill and bounded PREFILL_WARM in on_apply_end", old_on_apply_end, new_on_apply_end),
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
