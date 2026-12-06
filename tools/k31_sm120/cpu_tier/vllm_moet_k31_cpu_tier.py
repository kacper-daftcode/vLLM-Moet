"""Runtime of the CPU expert tier of the Kimi-K3.1-Pro hybrid inside vLLM: what the patched mxfp4.py, b12x.py and
model_runner.py call (patch_vllm_k31_cpu_tier.py installs it next to them with cpu_tier.py, cpu_tier_gpu.py,
slot_policy.py, placement_manager.py, the extension's sources and the host library). The port of the
DeepSeek-V4.1 hybrid's runtime (tools/dsv41_5090/cpu_tier/vllm_moet_cpu_tier.py) to this model, with one structural
difference: b12x serves SiTU through its dynamic kernel, whose arithmetic a CPU kernel cannot reproduce, so a hybrid
layer's decode calls (up to 8 tokens) do not go through b12x's dispatcher at all - the runtime launches b12x's
compact W4A8 micro path with the SiTU activation (../b12x_compact_situ/patch_flashinfer_b12x_compact_situ.py) itself:

    rows quant -> publish (the missing pairs and the quantized tokens to the host; the kernel's ids remapped to
    slots, -1 for missing) -> projections / activation / FC2 on the resident pairs -> wait + inject (the host's
    rows) -> b12x's top-k sum on the router's ids

Larger calls (prefill) stay on b12x's planned path with the ids remapped to slots; their missing experts are
streamed from the store through a scratch pool and added by further planned runs.

NOT YET RUN ON A GPU: written against vLLM's and FlashInfer's sources. test_runtime_host.py runs this module's Python
against the real host tier with stand-ins for b12x, the extension and torch.cuda - the bookkeeping, not the kernels
and not the stream order. Everything is a no-op unless VLLM_MOET_K31_CPU_TIER=1.

Serving: a decode step of at most 8 tokens (--max-num-seqs x (1 + draft tokens) <= 8) and CUDA graphs of at most 8
tokens (--max-cudagraph-capture-size 8): a larger MoE call computes its missing experts on the eager path with host
syncs, which a graph replay would skip - inside a capture it is refused.

Two modes:
  dummy (no ..._STORE): vLLM loads every expert of a layer onto the GPU (a model with few experts per layer and
      --load-format dummy); the records are dumped from those tensors into pinned memory and the resident subset is
      what b12x prepares.
  store (..._STORE=<dir>): the real checkpoint. A layer's expert parameters are created with R rows (resident +
      spare slots) and vLLM's loader maps a resident expert to its slot and skips the rest; the records come from
      build_store.py's files. With ..._STORE_RESIDENTS=1 the resident slots are filled from the store's files too,
      so the checkpoint served needs no routed expert but one per layer (the loader must see the parameters' names).

Environment (prefix VLLM_MOET_K31_CPU_TIER_):
  (no suffix)=1          on
  RESIDENT=<int>         resident experts per layer (default: all = a hybrid without misses); or
  PLACEMENT=<json>       {"layers": {"<model layer>": {"resident": [...]}}} (or a list indexed by the model layer)
  SPARE=<int>            empty slots per layer on top of the residents, filled by promotions (default 0)
  TABLES=<dir>           k31_situ_gate.f32, k31_situ_up.f32, b12x_ue8m0_inv.f32 (the GPU's activation tables, from
                         ../b12x_compact_situ/test_compact_situ.py: without them the CPU kernel runs on its fp64
                         model and its rows are not the GPU's bits) and b12x_layout_{w13,w13s,w2,w2s}.npy (the
                         prepared weight layout, from b12x_layout_probe.py on a GPU or b12x_layout.py's formulas:
                         without them no promotions and no streamed prefill)
  STORE_PINNED=<int>     with STORE_MODE=nonresident: only the first <int> residents of a layer's placement list are
                         without a record (they never leave the GPU); the other residents have one, so a promotion
                         may evict them - the slots that follow the text being served. Default: every resident is
                         pinned (promotions then only fill SPARE slots). Each resident with a record costs one
                         record of host memory per layer and rank.
  STORE=<dir>, STORE_MODE=nonresident|all (which records are held in DRAM), STORE_RESIDENTS=1, STORE_DIRECT=1
                         (O_DIRECT loader), STORE_NVME=1 + STORE_DRAM_RECORDS=N + STORE_NVME_QD=8 (the store tail:
                         N records per layer in DRAM, the others read from the files on a miss)
  DUMMY_WEIGHTS=1        (dummy mode) seeded, per-layer different MXFP4 experts with scales 118..126
  TIMEOUT_MS=500         the wait kernel's bound; a timeout fails the step closed
  MAX_PROMOTIONS=4       per layer per step (0 = static placement only); PROMOTE_WINDOW=12 steps (0 = every miss)
  SCRATCH=<int>          slots of the prefill scratch pool (0 = the missing experts of calls above 8 tokens are NOT
                         computed: decode-only serving)
  PREFILL_FP32=1|2       how the streamed rounds of a call above 8 tokens are added to the resident run's output.
                         Default (0): each round's bf16 partial sum is added to the bf16 output - every addition
                         rounds the running sum to bf16, and the result depends on which experts are resident.
                         1: the partial sums are added in fp32 and the total is rounded to bf16 once. 2: as 1, and
                         the rounds' partial sums are taken from b12x as fp32 when it writes them (checked on the
                         first round against the bf16 run of the same round; else as 1).
  FAST_MATH=1            the compact kernels' fast-math flag (the tables must be probed with the same value)
  POOL_SMT=1             the kernel pool also takes the SMT siblings of its cores (twice the threads; the kernel
                         waits on host memory more than it computes)
  PCIE_IPC_WIDTHS=3584   (with PCIE_IPC_REBIND=1) further tensor widths the PCIe IPC all-reduce takes besides the
                         model's hidden size: vLLM's wrapper prepares and admits only [tokens, hidden size], so the
                         latent MoE's all-reduce of the routed experts' output (3584 wide) stays on NCCL. The
                         workspace is tuned and prepared for these widths too (one workspace: its layout depends on
                         the largest tensor only) and the wrapper admits them.
  TAIL_TIER2=1           the latent MoE's tail always takes vLLM's column-parallel tier (each rank up-projects its
                         own 1/8 of the hidden rows from the replicated weight, the result rides in the final
                         all-reduce) instead of the tier that multiplies by the whole replicated up-projection on
                         every rank for small token counts; the shared experts stay on their stream
  PCIE_IPC_REBIND=1      with vLLM's VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=1 (FlashInfer's all-reduce for small
                         tensors between PCIe-only cards): vLLM sets that workspace up on the worker's default stream
                         and then runs the model on the runner's own stream, which the workspace refuses. With this
                         switch a call from another stream, outside a capture, synchronises the device and moves
                         the binding (what FlashInfer's rebind_stream is for) instead of failing.
  CCDS_PER_RANK=2, POOL_THREADS, RANK_CPUS="a-b;c-d;..", RANK_DISPATCHERS="x,y,..", RANK_MAIN_CPUS, RANK_OTHER_CPUS,
  PIN=1                  the CPU layout: by default rank r takes CCDS_PER_RANK CCDs of 8 cores from core
                         8 * CCDS_PER_RANK * r on - the first core for this process's main thread, the second for the
                         dispatcher, the rest for the kernel pool; the other threads go to the SMT siblings of the
                         first two. The RANK_* lists give every rank's values.
  LOG=1, LOG_EVERY=100   KPI lines
  PROFILE=1              a line per step that had a MoE call above 8 tokens: the step's time by module class and by the
                         tier's own parts (k31_step_profile.py; every module call then synchronises the device, so the
                         session's speeds are not the server's); PROFILE_LOG_RANKS=0,1 the ranks that print it
  KERNEL_WINDOW_STEPS=<n>  once, after KERNEL_WINDOW_AFTER=300 steps: n steps under torch.profiler on the ranks of
                         PROFILE_LOG_RANKS, then a table of the device's kernels by name (launches per step, mean
                         duration, device time per step) - the kernels of a replayed CUDA graph included
  HASH_FILE=<path>       diagnostics of repeatability: every decode call of a hybrid layer adds, in-graph, a checksum
                         of its input and of its output to a device table; after each step the tables go into a host
                         ring of the last 600 steps (one device read per step), and when <path> appears or its
                         modification time changes the ring is written to <path>.rank<r>.json (ranks of
                         PROFILE_LOG_RANKS). Two identical requests can then be compared step by step and layer by
                         layer, and one rank against another.
  KERNEL_WINDOW_FILE=<path>  a window of KERNEL_WINDOW_STEPS (default 40) steps starts 20 steps after this file
                         appears or its modification time changes (touch it, then send a request): as often as wanted
  PROFILE=2              as 1, and the decode steps too (they must run eagerly: --enforce-eager): one line per
                         PROFILE_DECODE_EVERY=50 steps with their mean time by frame; the tier's parts of a decode
                         call are frames of their own (the wait for the CPU tier among them)
  DEBUG_COMPACT=1        eager runs only (--enforce-eager; needs SCRATCH >= the routed experts of a call): every
                         compact call recomputed with all its routed experts in the scratch pool, without the tier -
                         the all-resident reference of this boot; route rows and layer output compared bit for bit
  CAPTURE_DIR=<dir>      calibration capture for a conversion of the routed experts (rank 0 only, calls above 8
                         tokens): per hybrid layer the Hessian of the experts' input, H = sum x x^T (the product on
                         the device, the sum in fp64 on the host), and every CAPTURE_STRIDE=64-th input row (fp16, at
                         most CAPTURE_ROWS=8192 per layer). Nothing is recorded before <dir>/begin exists (looked
                         for when a call reaches the first hybrid layer): the server's own start-up runs with made-up
                         inputs stay out. A layer is written - H_layer<NN>.pt {"H" fp32, "count"} and
                         x_layer<NN>.pt, NN = the model layer minus one - once it has seen CAPTURE_TOKENS tokens, and
                         every layer is written when <dir>/flush appears (the file is then renamed to flushed).
                         With them r_layer<NN>.pt, what the router did with those inputs: "ids" / "w", the routes
                         of the kept rows (int16 / fp16, row for row with x_layer); per expert over ALL tokens
                         "tokens" (how many it was routed), "w2" (the sum of its squared router weights), "m1" and
                         "m2" (sum w^2 x and sum w^2 x^2 over its tokens, [experts, width] fp32: the mean and the
                         diagonal of the Hessian an expert really sees); "energy" = trace(H); "big" = the first
                         256 rows whose squared norm is above CAPTURE_BIG=16 times the median of their call (fp32),
                         "big_count" and "big_energy" of all such rows (they can be taken out of H afterwards);
                         "s1" = sum x over all tokens. CAPTURE_FULL=<model layers, comma separated>: of these
                         layers EVERY row is kept with its route (2 x width bytes per token and layer, on the host
                         until the layer is written), for studies of what single experts see.
                         An error inside the capture switches it off and leaves <dir>/error; the engine goes on.
                         Costs one fp32 copy of the call's input, one product of the input width squared and two
                         of experts x tokens x width per call.
  DEBUG_PREFILL=1, DEBUG=1, DUMP_DIR, DUMP_MAX
"""
from __future__ import annotations

import atexit
import os
import re
import sys
import threading
import time

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
if os.path.isdir(os.path.join(_HERE, "torch_ext")):   # the patcher's build of the extension: the rank processes load it
    os.environ.setdefault("K31_CPU_TIER_EXT_DIR", os.path.join(_HERE, "torch_ext"))

_PREFIX = "VLLM_MOET_K31_CPU_TIER"


def _env(name: str, default: str = "") -> str:
    return os.environ.get(f"{_PREFIX}_{name}", default)


ENABLED = os.environ.get(_PREFIX, "0") == "1"
DEBUG = _env("DEBUG", "0") == "1"
DEBUG_PREFILL = _env("DEBUG_PREFILL", "0") == "1"
DEBUG_COMPACT = _env("DEBUG_COMPACT", "0") == "1"
DUMP_DIR = _env("DUMP_DIR")
DUMP_MAX = int(_env("DUMP_MAX", "400"))
CAPTURE_DIR = _env("CAPTURE_DIR")
CAPTURE_ROWS = int(_env("CAPTURE_ROWS", "8192"))
CAPTURE_STRIDE = max(1, int(_env("CAPTURE_STRIDE", "64")))
CAPTURE_TOKENS = int(_env("CAPTURE_TOKENS", "0"))
CAPTURE_BIG = float(_env("CAPTURE_BIG", "16"))
CAPTURE_FULL = frozenset(int(v) for v in _env("CAPTURE_FULL", "").split(",") if v.strip())
CAPTURE_BIG_ROWS = 256
STORE = _env("STORE")
STORE_MODE = _env("STORE_MODE", "nonresident")
STORE_PINNED = _env("STORE_PINNED")
STORE_RESIDENTS = _env("STORE_RESIDENTS", "0") == "1"
STORE_DIRECT = _env("STORE_DIRECT", "0") == "1"
STORE_NVME = _env("STORE_NVME", "0") == "1"
STORE_DRAM_RECORDS = int(_env("STORE_DRAM_RECORDS", "0"))
STORE_NVME_QD = int(_env("STORE_NVME_QD", "8"))
SPARE = int(_env("SPARE", "0"))
TABLES = _env("TABLES")
LOG = _env("LOG", "0") == "1"
LOG_EVERY = int(_env("LOG_EVERY", "100"))
SCRATCH_SLOTS = int(_env("SCRATCH", "0"))
PREFILL_FP32 = int(_env("PREFILL_FP32", "0"))
FAST_MATH = _env("FAST_MATH", "1") == "1"
MAX_PROMOTIONS = int(_env("MAX_PROMOTIONS", "3"))
PROMOTE_WINDOW = int(_env("PROMOTE_WINDOW", "12"))
PREFILL_WARM = int(_env("PREFILL_WARM", "128"))
# [vllm-moet] k31 r9 core (Patches B & D)
WARM_ALL_TILES = _env("WARM_ALL_TILES", "1") not in ("", "0", "false", "False")
PREFILL_FAST_PLAN = os.environ.get("VLLM_MOET_K31_PREFILL_FAST_PLAN", "1") not in ("", "0", "false", "False")
PROFILE = _env("PROFILE", "0") in ("1", "2")
PROFILE_DECODE_EVERY = int(_env("PROFILE_DECODE_EVERY", "50")) if _env("PROFILE", "0") == "2" else 0
PROFILE_LOG_RANKS = {int(r) for r in _env("PROFILE_LOG_RANKS", "0,1").split(",") if r}
KERNEL_WINDOW_STEPS = int(_env("KERNEL_WINDOW_STEPS", "0"))
KERNEL_WINDOW_AFTER = int(_env("KERNEL_WINDOW_AFTER", "300"))
KERNEL_WINDOW_FILE = _env("KERNEL_WINDOW_FILE")
HASH_FILE = _env("HASH_FILE")
HID, INTER, TOPK = 3584, 3072, 16
COMPACT_MAX_TOKENS = 8      # b12x's compact micro path takes one to eight tokens; the mailbox holds 8 x 16 pairs
NAMES = ("w13", "w13s", "w2", "w2s")


def _log(msg: str) -> None:
    print(f"[moet-k31-cpu-tier] rank {_rank()}: {msg}", flush=True)


class _LayerCfg:
    """One hybrid layer, known from create_weights on (store mode) or from process_weights_after_loading (dummy)."""

    def __init__(self, li: int, name: str, model_layer: int, E: int, residents: list, spare: int):
        self.li, self.name, self.model_layer, self.E = li, name, model_layer, E
        self.residents = residents
        self.R = len(residents) + spare
        self.slot_of = {e: s for s, e in enumerate(residents)}


class _Weights:
    """b12x's prepared storages of a set of expert slots - a layer's pool or the scratch pool - as the compact launch
    takes them."""

    def __init__(self, views: dict, rows: int):
        self.w13, self.w13s, self.w2, self.w2s = (views[k] for k in ("w13_rp", "w13_sfb", "w2_rp", "w2_sfb"))
        self.rows = rows
        ir = S.I
        want = dict(w13=2 * ir * (HID // 2), w13s=2 * ir * (HID // 32), w2=HID * (ir // 2), w2s=HID * (ir // 32))
        for name, t in zip(NAMES, (self.w13, self.w13s, self.w2, self.w2s)):
            got = t.numel() * t.element_size()
            if got != rows * want[name]:
                raise RuntimeError(f"[moet-k31-cpu-tier] b12x's prepared {name} holds {got} B for {rows} slots, the record's "
                                   f"share is {want[name]} B per slot: not the layout the pool and the repack assume")


class _State:
    def __init__(self):
        self.lock = threading.Lock()
        self.tier = None
        self.manager = None
        self.lib = None                             # cpu_tier.HostLib of this TP geometry
        self.tp = 0                                 # 8 or 4
        self.I = 0                                  # intermediate rows per rank (384 / 768)
        self.rec = 0                                # record bytes
        self.pools: list = []                       # placement_manager.ResidentPool per hybrid layer
        self.cfgs: dict = {}                        # id(layer module) -> cfg
        self.layers: list = []                      # cfgs by hybrid index
        self.skip: set = set()                      # id(layer) of MoE layers left on the GPU (geometry)
        self.E = 0
        self.remapped: list = []                    # per layer [COMPACT_MAX_TOKENS * TOPK] int32: the ids the compact kernel runs
        self.arena: dict = {}                       # dummy mode: li -> pinned arena base (E records)
        self.store = None                           # store mode: cpu_tier.ExpertStore
        self.weights: dict = {}                     # li -> _Weights (attached at the layer's first compact call)
        self.compact = None                         # _Compact
        self.scratch = None                         # _Scratch (prefill streaming, debug references)
        self.prof = None                            # StepProfile (PROFILE=1)
        self.kernel_window = None                   # KernelWindow (KERNEL_WINDOW_STEPS, KERNEL_WINDOW_FILE)
        self.kernel_window_mtime = 0
        self.hash = None                            # HASH_FILE: int64 [2, layers] device table (input, output checksums)
        self.hash_ring: list = []                   # (step, tokens of the last compact call, [in], [out]) of the last steps
        self.hash_mtime = 0
        self.hash_tokens = 0
        self.layout = None                          # the layout probe's permutations on the device, or None
        self.layer_modules: dict = {}
        self.impls: dict = {}
        self.step = 0
        self.ctx = threading.local()
        self.created = False
        self.in_live_step = False
        self.step_had_prefill = False
        self.need_prefill_sync = False
        self.seen_tokens: set = set()
        self.seen_compact: set = set()
        self.noncompact_reported: set = set()
        self.warmed_dynamic: set = set()
        self.warmed_scratch_dynamic: bool = False
        self.kpi = dict(pairs_all=0, pairs_cpu=0, busy_ns=0, tier_steps=0, promotions=0, last_log_t=time.time())
        self.capture: dict = {}                     # CAPTURE_DIR: li -> dict(H, count, rows, kept, phase, written, r)
        self.capture_on = False                     # CAPTURE_DIR/begin has been seen
        self.capture_failed = False                 # an exception in the capture: it is off for good


S = _State()


def _rank() -> int:
    try:
        from vllm.distributed import get_tensor_model_parallel_rank
        return int(get_tensor_model_parallel_rank())
    except Exception:
        return 0


# ---------------------------------------------------------------------------------------------------------------
# the rank's CPUs
# ---------------------------------------------------------------------------------------------------------------
def _parse_cpu_list(spec: str) -> list:
    out = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out.extend(range(int(a), int(b or a) + 1))
    return out


def _ranges(cpus: list) -> str:
    out, i = [], 0
    while i < len(cpus):
        j = i
        while j + 1 < len(cpus) and cpus[j + 1] == cpus[j] + 1:
            j += 1
        out.append(f"{cpus[i]}-{cpus[j]}" if j > i else str(cpus[i]))
        i = j + 1
    return ",".join(out)


def _siblings(cpu: int) -> list:
    """The other hardware threads of `cpu`'s core."""
    try:
        with open(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list") as f:
            return [c for c in _parse_cpu_list(f.read().strip()) if c != cpu]
    except (OSError, ValueError):
        return []


def _per_rank(name: str, sep: str):
    """This rank's entry of a per-rank list (the TP ranks' values separated by `sep`), or None."""
    spec = _env(name)
    if not spec:
        return None
    parts = spec.split(sep)
    if _rank() >= len(parts):
        raise RuntimeError(f"{_PREFIX}_{name} lists {len(parts)} ranks, this is rank {_rank()}")
    return parts[_rank()]


def _cpu_layout() -> dict:
    from cpu_tier import rank_cpus

    threads = _env("POOL_THREADS")
    lay = rank_cpus(_rank(), int(_env("CCDS_PER_RANK", "2")), pool_threads=int(threads) if threads else None)
    pool, disp, main = lay["pool"], lay["dispatcher_cpu"], lay["main_cpu"]
    v = _per_rank("RANK_CPUS", ";")
    if v:
        pool = _parse_cpu_list(v)
    if _env("POOL_SMT", "0") == "1":
        pool = pool + [s for c in pool for s in _siblings(c) if s not in pool]
    v = _per_rank("RANK_DISPATCHERS", ",")
    if v:
        disp = int(v)
    v = _per_rank("RANK_MAIN_CPUS", ",")
    if v:
        main = int(v)
    v = _per_rank("RANK_OTHER_CPUS", ";")
    other = _parse_cpu_list(v) if v else [s for c in (main, disp) for s in _siblings(c)]
    return dict(pool=pool, dispatcher=disp, main=main, other=other or [main])


def _pin_process(layout: dict) -> str:
    """The calling (main) thread to layout['main'], every other existing thread of the process to layout['other'];
    the tier's own threads pin themselves afterwards."""
    if _env("PIN", "1") != "1":
        return "no process pinning"
    me = threading.get_native_id()
    n_other = 0
    try:
        for tid in os.listdir(f"/proc/{os.getpid()}/task"):
            tid = int(tid)
            if tid == me:
                continue
            try:
                os.sched_setaffinity(tid, set(layout["other"]))
                n_other += 1
            except OSError:
                pass
        os.sched_setaffinity(0, {layout["main"]})
    except OSError as ex:
        return f"process pinning failed: {ex!r}"
    return f"main thread -> CPU {layout['main']}, {n_other} other threads -> {_ranges(sorted(layout['other']))}"


# ---------------------------------------------------------------------------------------------------------------
# layers, placement
# ---------------------------------------------------------------------------------------------------------------
def _num_hidden_layers() -> int:
    limit = int(_env("TARGET_LAYERS", "0"))
    if limit:
        return limit
    try:
        from vllm.config import get_current_vllm_config
        return int(get_current_vllm_config().model_config.hf_text_config.num_hidden_layers)
    except Exception:
        return 10 ** 9


def _model_layer(layer):
    m = re.search(r"layers\.(\d+)\.", getattr(layer, "layer_name", "") or "")
    return int(m.group(1)) if m else None


def is_target_layer(layer) -> bool:
    """A routed-expert layer of the served model (a draft model's layers carry indices past num_hidden_layers)."""
    idx = _model_layer(layer)
    return idx is not None and idx < _num_hidden_layers()


_PLACEMENT = None


def _residents_of(model_layer: int, E: int) -> list:
    global _PLACEMENT
    placement = _env("PLACEMENT")
    if placement:
        if _PLACEMENT is None:
            import json
            with open(placement) as f:
                _PLACEMENT = json.load(f)["layers"]
        entry = _PLACEMENT[str(model_layer)] if isinstance(_PLACEMENT, dict) else _PLACEMENT[model_layer]
        return [int(e) for e in entry["resident"] if e < E]
    R = int(_env("RESIDENT", str(E)))
    return list(range(min(R, E)))


def _geometry(hidden_size: int, intermediate_size_per_partition: int) -> int:
    """The TP size whose slice this layer geometry is (8 or 4), 0 = not one the CPU kernel computes."""
    if hidden_size != HID or intermediate_size_per_partition not in (INTER // 8, INTER // 4):
        return 0
    return INTER // intermediate_size_per_partition


def _set_geometry(tp: int, name: str) -> None:
    with S.lock:
        if S.tp == 0:
            from cpu_tier import host_lib
            S.tp, S.I = tp, INTER // tp
            S.lib = host_lib(tp)
            S.rec = S.lib.RECORD_BYTES
        elif S.tp != tp:
            raise RuntimeError(f"layer {name}: a TP{tp} slice, the earlier layers are TP{S.tp} slices")


def _register(layer, E: int) -> _LayerCfg:
    cfg = S.cfgs.get(id(layer))
    if cfg is not None:
        return cfg
    li = len(S.layers)
    ml = _model_layer(layer)
    ml = li if ml is None else ml
    cfg = _LayerCfg(li, getattr(layer, "layer_name", f"layer{li}"), ml, E, _residents_of(ml, E), SPARE)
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
    return cfg.R


def _seed_dummy_weights(layer_idx: int, w13: torch.Tensor, w13s: torch.Tensor, w2: torch.Tensor, w2s: torch.Tensor) -> None:
    g = torch.Generator(device=w13.device).manual_seed(1000 + layer_idx)
    for packed in (w13, w2):
        v = torch.randint(0, 256, packed.shape, dtype=torch.int32, device=packed.device, generator=g)
        mag = v & 0x77
        nonzero = (mag | (mag >> 1) | (mag >> 2)) & 0x11
        packed.copy_((v & (0x77 | (nonzero << 3))).to(torch.uint8))
    for sc in (w13s, w2s):
        sc.copy_(torch.randint(118, 127, sc.shape, dtype=torch.int32, device=sc.device, generator=g).to(torch.uint8))


# ---------------------------------------------------------------------------------------------------------------
# the records
# ---------------------------------------------------------------------------------------------------------------
def _ensure_store() -> None:
    """The records the CPU tier computes from, in host memory on the rank's NUMA node: all experts, or all but the
    static residents (which never leave the GPU). Loaded at the first process_weights_after_loading."""
    if S.store is not None:
        return
    from cpu_tier import ExpertStore

    layers = [c.model_layer for c in S.layers]
    mask = np.ones((len(layers), S.E), dtype=np.uint8)
    if STORE_MODE != "all":
        for c in S.layers:
            mask[c.li, c.residents if STORE_PINNED == "" else c.residents[:int(STORE_PINNED)]] = 0
    cpus = _cpu_layout()["pool"]
    node = int(S.lib.lib.cpu_tier_node_of_cpu(cpus[0]))
    tail = {}
    if STORE_NVME and STORE_DRAM_RECORDS > 0:
        per_layer = int(mask.sum(axis=1).max())
        if STORE_DRAM_RECORDS >= per_layer:
            _log(f"store tail: STORE_DRAM_RECORDS={STORE_DRAM_RECORDS} >= the store's {per_layer} records per layer - the tail "
                 f"is off, every record in DRAM")
        else:
            tail = dict(dram_records=STORE_DRAM_RECORDS, spare_slots=STORE_NVME_QD + 4, tail_qd=STORE_NVME_QD,
                        prefill_sets=1 if SCRATCH_SLOTS else 0, prefill_slots=SCRATCH_SLOTS)
    t0 = time.perf_counter()
    S.store = ExpertStore(STORE, _rank(), layers, n_experts=S.E, mask=mask, nthreads=16, lib=S.lib, cpus=cpus,
                          numa_node=node if node >= 0 else None, direct=STORE_DIRECT, **tail)
    _log(f"store {STORE} ({STORE_MODE}{'' if STORE_PINNED == '' or STORE_MODE == 'all' else f', the first {int(STORE_PINNED)} residents of a layer pinned'}): "
         f"{S.store.n_records} records = {S.store.nbytes / 1e9:.1f} GB on NUMA node {node}, read "
         f"{S.store.load_seconds:.1f} s, alloc + read {time.perf_counter() - t0:.1f} s"
         + (f"; store tail: {STORE_DRAM_RECORDS} records per layer in DRAM, {S.store.n_cold} cold on NVMe, arena "
            f"{S.store.n_slots} slots, prefill arena {S.store.prefill_sets} x {S.store.prefill_slots} records" if tail else ""))


def _has_record(li: int, e: int) -> bool:
    """The CPU tier can compute (layer, expert): its record is in DRAM, or (store tail) cold on NVMe."""
    if S.store is not None:
        return int(S.store.slot_of[li, e]) >= 0 or (S.store.tail and bool(S.store.cold[li, e]))
    return li in S.arena


def _record_ptr(li: int, e: int) -> int:
    """The host address of a record that is in DRAM (0 = it is not). Store-tail callers that copy from a record use
    _acquire_records / prefill_fetch, which read cold records and pin."""
    if S.store is not None:
        s = int(S.store.slot_of[li, e])
        return S.store.base + s * S.rec if s >= 0 else 0
    return S.arena[li] + e * S.rec if li in S.arena else 0


def _acquire_records(li: int, experts: list):
    """Host pointers of the experts' records (cold ones read now and pinned, store tail) and a release callable for
    when the copies that use them have completed."""
    if S.store is None or not S.store.tail:
        ptrs = [_record_ptr(li, e) for e in experts]
        if not all(ptrs):
            raise KeyError((li, [e for e, p in zip(experts, ptrs) if not p]))
        return ptrs, (lambda: None)
    ptrs, got = [], []
    for e in experts:
        p = S.tier.record_acquire(li, e)
        if not p:
            for e2 in got:
                S.tier.record_release(li, e2)
            raise RuntimeError(f"[moet-k31-cpu-tier] record ({li}, {e}) could not be acquired from the store tail")
        ptrs.append(p)
        got.append(e)

    def release(_li=li, _got=got):
        for e in _got:
            S.tier.record_release(_li, e)
    return ptrs, release


def _record_host(li: int, e: int) -> np.ndarray:
    """A copy of the record's bytes on the host (debug paths)."""
    import ctypes
    ptrs, release = _acquire_records(li, [e])
    out = np.ctypeslib.as_array((ctypes.c_uint8 * S.rec).from_address(ptrs[0])).copy()
    release()
    return out


def _fill_residents_from_store(cfg: _LayerCfg, w13, w2, w13_scale, w2_scale) -> float:
    """Store mode with STORE_RESIDENTS: the resident slots' parameters from the store's files (the records are the
    loader's slices byte for byte), so the served checkpoint need not hold them. Returns the seconds it took."""
    import k31_mxfp4 as K

    t0 = time.perf_counter()
    path = os.path.join(STORE, f"rank{_rank()}", f"layer{cfg.model_layer:02d}.bin")   # build_store.py's file of the layer
    ir = S.I
    fd = os.open(path, os.O_RDONLY)
    try:
        for s, e in enumerate(cfg.residents):
            rec = np.frombuffer(os.pread(fd, S.rec, e * S.rec), dtype=np.uint8)
            if rec.size != S.rec:
                raise RuntimeError(f"{path}: short read of expert {e}'s record")
            p = K.split_record(rec, S.tp)
            w13[s, :ir].copy_(torch.from_numpy(p["w1n"].copy()))
            w13[s, ir:].copy_(torch.from_numpy(p["w3n"].copy()))
            w13_scale[s, :ir].copy_(torch.from_numpy(p["w1s"].copy()))
            w13_scale[s, ir:].copy_(torch.from_numpy(p["w3s"].copy()))
            w2[s].copy_(torch.from_numpy(p["w2n"].copy()))
            w2_scale[s].copy_(torch.from_numpy(p["w2s"].copy()))
        if hasattr(os, "posix_fadvise"):
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)   # the page cache does not keep a second copy
    finally:
        os.close(fd)
    return time.perf_counter() - t0


def _layout_origin() -> str:
    """What the tables' own description says about where they come from (b12x_layout.py writes it)."""
    import json
    try:
        with open(os.path.join(TABLES, "b12x_layout.json")) as f:
            return str(json.load(f).get("origin", "origin not recorded"))
    except (OSError, ValueError):
        return "origin not recorded"


def _create_tier_if_needed(device: torch.device) -> None:
    """Deferred until every hybrid layer is registered (the first MoE call of the first forward)."""
    if S.created:
        return
    from cpu_tier_gpu import CpuTier
    from placement_manager import PlacementManager, load_layout

    n_layers = len(S.layers)
    layout = _cpu_layout()
    pin_msg = _pin_process(layout)
    have = {f: bool(TABLES) and os.path.exists(os.path.join(TABLES, f)) for f in
            ("k31_situ_gate.f32", "k31_situ_up.f32", "b12x_ue8m0_inv.f32", "b12x_layout_w13.npy")}
    if all(have[f] for f in ("k31_situ_gate.f32", "k31_situ_up.f32", "b12x_ue8m0_inv.f32")):
        S.lib.init_tables(TABLES)
        tables_msg = f"activation tables from {TABLES}"
    else:
        tables_msg = "NO activation tables of the GPU: the CPU kernel runs on its fp64 model, its rows are not the GPU's bits"
    S.tier = CpuTier(S.lib, n_layers, S.E, layout["pool"], layout["dispatcher"], device,
                     timeout_ms=float(_env("TIMEOUT_MS", "500")), main_cpu=layout["main"])
    ext = S.tier.ext
    n_rec = 0
    tail = S.store is not None and S.store.tail
    store_uva_mapped = False
    if S.store is not None:
        S.store.attach(S.tier)
        n_rec = S.store.n_records + S.store.n_cold
        import fcntl
        for base, nbytes, what in ((S.store.base, S.store.nbytes, "the store's arena"),
                                   (S.store.prefill_base, S.store.prefill_sets * S.store.prefill_slots * S.rec, "the prefill arena")):
            if base and nbytes:
                # Register in record-aligned ~1 GiB chunks serialized across ranks: registering 155 GB x 8 ranks in one
                # shot triggers Linux FOLL_LONGTERM CMA migration on ~100 GiB simultaneously and deadlocks in reclaim_throttle.
                chunk = 512 * S.rec   # exact multiple of 4096 B and S.rec so no record crosses a registered chunk
                t_reg = time.perf_counter()
                rc, chunks, off = 0, 0, 0
                all_uva = hasattr(ext, "try_device_ptr")
                with open("/tmp/moet_k31_host_register.lock", "w") as lfd:
                    while off < nbytes:
                        sz = min(chunk, nbytes - off)
                        if off + sz == nbytes and (sz % 4096):
                            sz = ((sz + 4095) // 4096) * 4096
                        fcntl.flock(lfd, fcntl.LOCK_EX)
                        try:
                            rc = int(ext.host_register(base + off, sz))
                        finally:
                            fcntl.flock(lfd, fcntl.LOCK_UN)
                        if rc != 0:
                            all_uva = False
                            break
                        if all_uva and int(ext.try_device_ptr(base + off)) != (base + off):
                            all_uva = False
                        off += sz
                        chunks += 1
                if rc != 0:
                    _log(f"WARNING cudaHostRegister of {what} ({nbytes / 1e9:.1f} GB) failed at chunk {chunks} with CUDA error {rc}: host-to-device "
                         f"copies from it are not DMA transfers (promotions and the streamed prefill block the stream's thread)")
                else:
                    if what == "the store's arena":
                        store_uva_mapped = all_uva
                    _log(f"cudaHostRegister of {what} ({nbytes / 1e9:.1f} GB) in {chunks} chunks took {time.perf_counter() - t_reg:.1f} s"
                         f" (UVA GPU-mapped={all_uva})")
    else:
        all_uva = hasattr(ext, "try_device_ptr") and bool(S.arena)
        for li in range(n_layers):
            if li in S.arena and all_uva and int(ext.try_device_ptr(S.arena[li])) != S.arena[li]:
                all_uva = False
            for e in range(S.E):
                if li in S.arena:
                    S.tier.set_record(li, e, _record_ptr(li, e))
                    n_rec += 1
        store_uva_mapped = all_uva
    promotions = MAX_PROMOTIONS
    if have["b12x_layout_w13.npy"]:
        S.layout = load_layout(TABLES, device)
        ir = S.I
        want = dict(w13=2 * ir * HID, w13s=2 * ir * (HID // 32), w2=HID * ir, w2s=HID * (ir // 32))   # nibbles / bytes per slot
        got = {name: int(S.layout[name].numel()) for name in NAMES}
        if got != want or any(S.layout[name].dtype != torch.int32 for name in NAMES):
            raise RuntimeError(f"[moet-k31-cpu-tier] the layout tables in {TABLES} hold {got} int32 elements, a TP{S.tp} slice "
                               f"needs {want}: tables of another geometry?")
        layout_msg = f"layout tables: {_layout_origin()}"
    else:
        S.layout = None
        layout_msg = "NO layout tables"
        if promotions or SCRATCH_SLOTS or DEBUG_COMPACT:
            _log("NO layout tables (b12x_layout_*.npy): promotions, the streamed prefill and the debug references are off")
        promotions = 0
    if tail:
        rec_ptr, rec_rel = S.tier.record_acquire, S.tier.record_release
    else:
        rec_ptr, rec_rel = _record_ptr, None
    S.manager = PlacementManager(ext, S.layout, S.pools, torch.cuda.Stream(device=device), rec_ptr,
                                 max_promotions_per_layer=min(promotions, 64), window=PROMOTE_WINDOW,
                                 record_release=rec_rel, gpu_copy_ok=store_uva_mapped)
    # Eagerly attach every hybrid layer's prepared pool so fast_pol + prefill warming work from the very first prefill
    for li_a, impl_a in list(S.impls.items()):
        if li_a not in S.weights and hasattr(impl_a, "_prepared"):
            try:
                if impl_a._prepared() is not None:
                    _attach(impl_a, li_a)
            except Exception:
                pass
    if S.compact is None:   # the b12x warmup may have created it already (and compiled its kernels)
        S.compact = _Compact(device)
    S.tier.start(first_step=1)
    S.created = True

    def _shutdown():
        try:
            if LOG:
                tot = S.tier.totals()
                _log(f"exit: steps {S.step}, tier steps {tot['steps']} pairs {tot['pairs']} busy {tot['busy_ns'] / 1e9:.1f} s errors "
                     f"{tot['errors']}; pairs all {S.kpi['pairs_all']} cpu {S.kpi['pairs_cpu']} promotions {S.kpi['promotions']}"
                     f"{_debug_compact_summary()}")
                if S.scratch is not None:
                    _log(f"exit: scratch pool {S.scratch.calls} calls, {S.scratch.experts_streamed} experts streamed in "
                         f"{S.scratch.rounds} rounds{S.scratch.timing_summary()}")
            S.tier.stop()
            S.tier.close()   # frees the mapped mailboxes before the driver tears the process down
        except Exception:
            pass

    atexit.register(_shutdown)
    r_vals = sorted({c.R for c in S.layers})
    r_desc = f"{r_vals[0]} uniform" if len(r_vals) == 1 else f"buckets {r_vals} (total {sum(c.R for c in S.layers)})"
    pol_desc = (f"ewma(decay={S.manager.ewma_decay}, hyst={S.manager.ewma_hyst}, cd={S.manager.cooldown})"
                if S.manager.policy_mode == "ewma" else f"lru(window={PROMOTE_WINDOW}, cd={S.manager.cooldown})")
    copy_desc = f"gpu_kernel({S.manager.gpu_copy_ctas} CTAs)" if S.manager.use_gpu_copy else "cudaMemcpyAsync"
    _log(f"tier started: {n_layers} layers x {S.E} experts (TP{S.tp} slices, record {S.rec:,} B), slots {r_desc}, "
         f"resident {[len(c.residents) for c in S.layers][:3]}..., records {n_rec}, pool CPUs "
         f"{_ranges(layout['pool'])} ({len(layout['pool'])} threads), dispatcher {layout['dispatcher']}, {pin_msg}; {tables_msg}; "
         f"{layout_msg}; policy {pol_desc}, max_promotions {S.manager.policy.max_per_layer}, promo_h2d {copy_desc}, prefill_warm {PREFILL_WARM}; "
         f"scratch {SCRATCH_SLOTS} slots")


# ---------------------------------------------------------------------------------------------------------------
# called from vLLM's B12xExperts.process_weights_after_loading, BEFORE _prepare_experts
# ---------------------------------------------------------------------------------------------------------------
def on_process_weights(experts_impl, layer, w13: torch.Tensor, w2: torch.Tensor, w13_scale: torch.Tensor,
                       w2_scale: torch.Tensor):
    """Returns None (stock path) or (w13, w2, w13_scale, w2_scale) with R rows: what b12x prepares."""
    if not ENABLED or not is_target_layer(layer) or id(layer) in S.skip:
        return None
    name = getattr(layer, "layer_name", "?")
    tp = _geometry(int(w2.shape[1]), int(w2.shape[2]) * 2) if w2.dim() == 3 else 0
    ir = INTER // tp if tp else 0
    if tp == 0 or w13.dim() != 3 or tuple(w13.shape[1:]) != (2 * ir, HID // 2) or tuple(w13_scale.shape[1:]) != (2 * ir, HID // 32) \
            or tuple(w2_scale.shape[1:]) != (HID, ir // 32):
        _log(f"layer {name}: weights {tuple(w13.shape)} / {tuple(w2.shape)} are not a slice geometry the CPU kernel computes; "
             f"left on the GPU")
        S.skip.add(id(layer))
        return None
    _set_geometry(tp, name)
    from cpu_tier_gpu import tier_ext
    from placement_manager import ResidentPool

    E = int(getattr(layer, "global_num_experts", 0) or w13.shape[0])
    cfg = _register(layer, E)
    li = cfg.li
    how = "in pinned memory, from the loaded weights"
    if STORE:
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
                t[len(residents):] = 0   # spare slots: zeros until a promotion fills them
    else:
        # dummy mode: every expert's record from the loaded GPU weights into a pinned arena of this layer
        ext = tier_ext(w13.device, S.tp)
        base = int(ext.alloc_pinned(E * S.rec))
        for e in range(E):
            rec = torch.cat([w13[e, :ir].reshape(-1), w13_scale[e, :ir].reshape(-1), w13[e, ir:].reshape(-1),
                             w13_scale[e, ir:].reshape(-1), w2[e].reshape(-1), w2_scale[e].reshape(-1)])
            assert rec.numel() == S.rec, rec.numel()
            ext.host_view(base + e * S.rec, S.rec).copy_(rec.cpu())
        S.arena[li] = base
        idx = torch.tensor(residents + [0] * (cfg.R - len(residents)), dtype=torch.long, device=w13.device)
        sub = tuple(t.index_select(0, idx).contiguous() for t in (w13, w2, w13_scale, w2_scale))
        for t in sub:
            t[len(residents):] = 0
    pool = ResidentPool(li, E, cfg.R, w13.device, S.rec, record_ok=lambda e, _li=li: _has_record(_li, e))
    pool.place(residents)
    S.pools.append(pool)
    S.remapped.append(torch.full((COMPACT_MAX_TOKENS * TOPK,), -1, dtype=torch.int32, device=w13.device))
    _log(f"layer {cfg.name} -> hybrid layer {li}: {len(residents)} of {E} experts resident in {cfg.R} slots, records {how}")
    layer._moet_k31_layer = li
    experts_impl._moet_k31_layer = li
    S.layer_modules[li] = layer
    S.impls[li] = experts_impl
    return sub


# ---------------------------------------------------------------------------------------------------------------
# the compact SiTU path: a hybrid layer's decode calls
# ---------------------------------------------------------------------------------------------------------------
class _Compact:
    """b12x's compact W4A8 micro path with SiTU and its top-k sum, launched outside b12x's dispatcher. One workspace
    per token count, shared by the layers (they run one after another on the stream)."""

    def __init__(self, device: torch.device):
        import b12x.moe._shared.kernels.w4a8_compact_micro as CM
        from b12x._lib.quant.mxfp8_rows import quantize_mxfp8_rows_cute
        from b12x._lib.utils import current_cuda_stream
        from b12x.moe._shared.kernels.w4a16.kernel import _w4a16_topk_sum_launch_flat, compile_w4a16_topk_sum
        import inspect

        if "activation" not in inspect.signature(CM.launch_w4a8_compact_micro).parameters:
            raise RuntimeError("[moet-k31-cpu-tier] FlashInfer's compact W4A8 micro path has no activation option: apply "
                               "tools/k31_sm120/b12x_compact_situ/patch_flashinfer_b12x_compact_situ.py to the image")
        self.CM, self.quantize_rows, self.stream = CM, quantize_mxfp8_rows_cute, current_cuda_stream
        self._sum_launch, self._sum_compile = _w4a16_topk_sum_launch_flat, compile_w4a16_topk_sum
        self.device = device
        self.scratch: dict = {}      # tokens -> uint8 workspace
        self._ones: dict = {}        # slots -> fp32 ones (the unit global scales of MXFP4 experts)
        self.one = torch.ones(1, dtype=torch.float32, device=device)
        self.topk_sum = None
        self.ready: set = set()      # (tokens, slots) whose kernels are compiled
        # [vllm-moet] k31 fast sm120
        self._fused_moe = None
        if os.environ.get('VLLM_MOET_K31_FUSED_MOE', '0') == '1':
            import k31_fast_sm120 as _kf
            self._fused_moe = _kf.FusedMoeK31Runner(device)
            _log('VLLM_MOET_K31_FUSED_MOE=1: using persistent b12x_moe_fused_k31_sm120 kernel')

    def ones(self, rows: int) -> torch.Tensor:
        t = self._ones.get(rows)
        if t is None:
            t = self._ones[rows] = torch.ones(rows, dtype=torch.float32, device=self.device)
        return t

    def prepare(self, T: int, W: _Weights) -> None:
        """Workspace and compiled kernels for T tokens on W's slot count: one launch on zeros. Not during a capture."""
        if (T, W.rows) in self.ready:
            return
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(f"[moet-k31-cpu-tier] the compact SiTU path for {T} tokens x {W.rows} slots was not prepared "
                               f"before a CUDA graph capture (the b12x warmup did not see this token count)")
        if T not in self.scratch:
            self.scratch[T] = torch.zeros(self.CM.micro_scratch_nbytes(T, HID, S.I, TOPK), dtype=torch.uint8, device=self.device)
        self.ones(W.rows)
        if self.topk_sum is None:
            self.topk_sum = self._sum_compile(m=T, topk=TOPK, hidden_size=HID, element_dtype="bf16",
                                              route_ids_dtype=torch.int32, float32_output=False)
        x = torch.zeros(T, HID, dtype=torch.bfloat16, device=self.device)
        ids = (torch.arange(T * TOPK, dtype=torch.int32, device=self.device) % W.rows).view(T, TOPK).contiguous()
        wts = torch.full((T, TOPK), 1.0 / TOPK, dtype=torch.float32, device=self.device)
        out = torch.empty(T, HID, dtype=torch.bfloat16, device=self.device)
        self.reduce(self.launch(T, x, ids, wts, W), out, T, ids)
        self.ready.add((T, W.rows))

    def launch(self, T: int, x: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor, W: _Weights, quantize=None) -> torch.Tensor:
        """-> the route rows [T * 16, 3584] bf16 (a view of the workspace). `quantize` replaces the rows quant (the
        hybrid's: the same quant, then the publish kernel, which also writes `ids`)."""
        ones = self._ones[W.rows]
        if self._fused_moe is not None and S.I == 384 and W.rows <= getattr(self._fused_moe, 'max_experts', 1024):
            return self._fused_moe.launch(
                self.CM, self.scratch[T], T, x, ids, weights, W, ones, self.one, FAST_MATH, quantize)
        kw = {} if quantize is None else {"_prepared_quantize": quantize}
        return self.CM.launch_w4a8_compact_micro(
            scratch=self.scratch[T], a=x, topk_ids=ids, topk_weights=weights, w13=W.w13, w13_scales=W.w13s, w2=W.w2,
            w2_scales=W.w2s, alpha1=ones, alpha2=ones, input_scale=self.one, down_scale=self.one, max_tokens=T,
            num_topk=TOPK, swiglu_limit=None, fast_math=FAST_MATH, activation="situ", **kw)

    def reduce(self, route: torch.Tensor, output: torch.Tensor, T: int, router_ids: torch.Tensor) -> None:
        """b12x's top-k sum of the route rows into the layer output; a route whose router id is negative is skipped."""
        self._sum_launch(route, output, T, TOPK, HID, "bf16", int(self.stream()), route_expert_ids=router_ids,
                         launcher=self.topk_sum)


def _attach(experts_impl, li: int) -> None:
    """The layer's prepared storages as its pool (first compact call of the layer; after process_weights)."""
    from b12x.moe.fused_moe import _impl as b12x_impl

    rep = experts_impl._prepared().representation_for("w4a8_mx")
    if rep is None or getattr(rep, "n64_repack", False):
        raise RuntimeError(f"[moet-k31-cpu-tier] layer {li}: b12x did not materialize the ordinary repacked W4A8 layout the "
                           f"compact kernels read")
    W = _Weights(b12x_impl._w4a8_prepared_dict(rep), S.pools[li].R)
    S.pools[li].attach(W.w13, W.w13s, W.w2, W.w2s)
    S.weights[li] = W


def apply_compact(experts_impl, hidden_states: torch.Tensor, topk_ids: torch.Tensor, topk_weights: torch.Tensor,
                  output: torch.Tensor) -> bool:
    """From B12xExperts.apply, after the routing is normalized: a hybrid layer's call of up to 8 tokens runs here
    (True = `output` is written); anything else returns False and goes on to b12x's planned path."""
    li = getattr(experts_impl, "_moet_k31_layer", None)
    if li is None:
        return False
    T = int(hidden_states.shape[0])
    if T > COMPACT_MAX_TOKENS or int(topk_ids.shape[1]) != TOPK:
        return False
    if not S.created:
        with S.lock:
            _create_tier_if_needed(hidden_states.device)
    if li not in S.weights:
        with S.lock:
            _attach(experts_impl, li)
    C, W, P = S.compact, S.weights[li], S.pools[li]
    C.prepare(T, W)
    if T not in S.seen_compact:
        S.seen_compact.add(T)
        _log(f"compact SiTU path with {T} tokens, layer {li}")
    if li == 0:
        S.tier.step_begin()   # captured with the step: the device's forward counter
    remapped = S.remapped[li][: T * TOPK].view(T, TOPK)

    def quantize_and_publish(a, values, scale_rows, scale_mma):
        C.quantize_rows(a, values, scale_rows, scale_mma, expected_m=T)
        S.tier.publish(li, topk_ids, topk_weights, P.slot_table, values, scale_rows, T, remapped)

    prof = S.prof if S.prof is not None and S.prof.on else None
    if prof is not None:
        prof.note_tokens(T)
        prof.enter("k31: decode quant + publish + resident kernel")
    if HASH_FILE:
        if S.hash is None:
            S.hash = torch.zeros((2, len(S.layers)), dtype=torch.int64, device=hidden_states.device)
        S.hash_tokens = T
        S.hash[0, li] = hidden_states.view(torch.int16).to(torch.int64).sum()
    route = C.launch(T, hidden_states, remapped, topk_weights, W, quantize_and_publish)
    if prof is not None:
        prof.exit()
        prof.enter("k31: decode wait for the CPU tier + inject")
    S.tier.wait_inject(li, route)
    if prof is not None:
        prof.exit()
        prof.enter("k31: decode top-k sum")
    C.reduce(route, output, T, topk_ids)
    if HASH_FILE:
        S.hash[1, li] = output.view(torch.int16).to(torch.int64).sum()
    if prof is not None:
        prof.exit()
    if (DEBUG_COMPACT or DUMP_DIR) and not torch.cuda.is_current_stream_capturing():
        if DUMP_DIR:
            _dump_call(li, hidden_states, topk_ids, topk_weights, output)
        if DEBUG_COMPACT:
            _debug_compact_reference(experts_impl, li, hidden_states, topk_ids, topk_weights, output, route.clone(), remapped.clone())
    return True


_PCIE_IPC_PATCHED = False


def _patch_pcie_ipc_rebind() -> None:
    """PCIE_IPC_REBIND=1: FlashInferPcieIpcAllReduce.all_reduce moves the workspace's stream binding, after a device
    synchronisation, when the call comes from another stream than the one it is bound to (never inside a capture)."""
    global _PCIE_IPC_PATCHED
    if _PCIE_IPC_PATCHED or _env("PCIE_IPC_REBIND", "0") != "1":
        return
    _PCIE_IPC_PATCHED = True
    try:
        from vllm.distributed.device_communicators import flashinfer_pcie_ipc_all_reduce as M
    except Exception as ex:  # noqa: BLE001 - the backend is optional
        _log(f"PCIE_IPC_REBIND: vLLM's PCIe IPC all-reduce wrapper cannot be imported ({type(ex).__name__}: {ex}); nothing patched")
        return
    original = M.FlashInferPcieIpcAllReduce.all_reduce
    state = {"rebinds": 0}

    def all_reduce(self, inp):
        try:
            return original(self, inp)
        except RuntimeError as ex:
            if "already bound" not in str(ex) or torch.cuda.is_current_stream_capturing():
                raise
            torch.cuda.synchronize(self.device)
            self.workspace.rebind_stream()
            state["rebinds"] += 1
            if state["rebinds"] <= 4:
                _log(f"PCIe IPC all-reduce: the workspace's stream binding moved to the calling stream after a device "
                     f"synchronisation (rebind {state['rebinds']})")
            return original(self, inp)

    M.FlashInferPcieIpcAllReduce.all_reduce = all_reduce
    _log("PCIE_IPC_REBIND: vLLM's PCIe IPC all-reduce rebinds its workspace to the calling stream")
    widths = sorted({int(w) for w in _env("PCIE_IPC_WIDTHS").split(",") if w.strip()})
    if not widths:
        return
    original_setup = M.FlashInferPcieIpcAllReduce.setup

    def setup(self, *, hidden_dim, dtype, capture_sizes, tune_cache):
        fresh = self.workspace is None
        original_setup(self, hidden_dim=hidden_dim, dtype=dtype, capture_sizes=capture_sizes, tune_cache=tune_cache)
        ws = self.workspace
        if not fresh or ws is None or self.disabled:
            return
        batches = tuple(sorted({int(b) for b in capture_sizes if b > 0}))
        extra = [w for w in widths if w != int(hidden_dim) and w <= int(hidden_dim)]   # the workspace's max_numel is batches[-1] * hidden_dim
        if not extra:
            return
        torch.cuda.synchronize(self.device)
        ws.rebind_stream()
        ws.tune(extra, dtype=dtype, tune_group=self.tune_group)          # clears the prepared shapes: prepare all again
        ws.prepare([(b, h) for h in [int(hidden_dim)] + extra for b in batches], dtype=dtype)
        torch.cuda.synchronize(self.device)
        ws.rebind_stream()
        self._moet_k31_widths = frozenset([int(hidden_dim)] + extra)
        self._moet_k31_max_rows = batches[-1]
        _log(f"PCIe IPC all-reduce: also tuned and prepared for widths {extra} ({len(batches)} token counts up to {batches[-1]})")

    def should_use(self, inp):
        ws = self.workspace
        allowed = getattr(self, "_moet_k31_widths", None)
        if allowed is None:
            return original_should_use(self, inp)
        return bool(not self.disabled and ws is not None and inp.is_cuda and inp.is_contiguous() and inp.dim() == 2
                    and int(inp.shape[1]) in allowed and int(inp.shape[0]) <= self._moet_k31_max_rows
                    and inp.dtype == self.dtype and ws.supports(inp))

    original_should_use = M.FlashInferPcieIpcAllReduce.should_use
    M.FlashInferPcieIpcAllReduce.setup = setup
    M.FlashInferPcieIpcAllReduce.should_use = should_use
    _log(f"PCIE_IPC_WIDTHS: vLLM's PCIe IPC all-reduce will also take widths {widths}")


_TAIL_PATCHED = False


def _patch_tail_tier2() -> None:
    """TAIL_TIER2=1: LatentMoERunner._select_tail_tier returns the column-parallel tier wherever it would return the
    tier that up-projects from the whole replicated weight (the fused tail of SM100 devices is left alone)."""
    global _TAIL_PATCHED
    if _TAIL_PATCHED or _env("TAIL_TIER2", "0") != "1":
        return
    _TAIL_PATCHED = True
    try:
        from vllm.models.kimi_k3.nvidia import latent_moe_runner as R
        tier1, tier2 = R.LatentTailTier.ALLREDUCE_OVERLAP, R.LatentTailTier.COLUMN_PARALLEL
        original = R.LatentMoERunner._select_tail_tier
    except Exception as ex:  # noqa: BLE001 - another model family or another vLLM: nothing to patch
        _log(f"TAIL_TIER2: the latent MoE runner cannot be patched ({type(ex).__name__}: {ex}); nothing changed")
        return

    def _select_tail_tier(self, fused_output, shared_output):
        tier = original(self, fused_output, shared_output)
        return tier2 if tier is tier1 else tier

    R.LatentMoERunner._select_tail_tier = _select_tail_tier
    _log("TAIL_TIER2: the latent MoE tail takes the column-parallel tier at every token count")


def _dynamic_tile_warmup_tokens(E: int, topk: int = TOPK, max_tokens: int = 0) -> list[int]:
    """Representative token counts hitting every b12x W4A8 dynamic tile_m in {16, 32, 64}
    for `E` expert slots (matching _select_dynamic_tile_mn: <=16*E -> 16, <36*E -> 32, >=36*E -> 64),
    ensuring T*topk > 64 for tile_m=16 so decode_w4a8_candidate is False (exact prefill cache key)."""
    if E <= 0 or topk <= 0:
        return []
    lo_prefill = max(COMPACT_MAX_TOKENS + 1, (64 // topk) + 1)
    hi16 = (16 * E) // topk
    lo32 = hi16 + 1
    hi32 = (36 * E - 1) // topk
    lo64 = (36 * E + topk - 1) // topk
    ts: list[int] = []
    t16 = min(max(16, lo_prefill), max(1, hi16))
    if t16 > 0 and (max_tokens <= 0 or t16 <= max_tokens):
        ts.append(t16)
    if lo32 <= hi32 and (max_tokens <= 0 or lo32 <= max_tokens):
        ts.append(lo32)
    if lo64 > 0 and (max_tokens <= 0 or lo64 <= max_tokens):
        ts.append(lo64)
    return sorted(set(ts))


def _warm_dynamic_all_tiles(experts_impl, layer, li: int, token_counts) -> None:
    """Warm all b12x dynamic (E, tile_m in {16, 32, 64}) regimes for resident bucket E and scratch pool."""
    from vllm.model_executor.layers.fused_moe.b12x import _b12x_scratch_nbytes, _run_b12x_moe_plan

    W = S.weights[li]
    device = W.w13.device
    in_dtype = experts_impl.moe_config.in_dtype
    max_T = max((int(c) for c in token_counts if int(c) > 0), default=0)
    use_fp32 = _det_fp32_enabled()
    apply_rw = bool(getattr(layer, 'apply_router_weight_on_input', False))

    # 1. Resident bucket E = W.rows
    E_res = int(W.rows)
    if E_res not in S.warmed_dynamic:
        prepared = experts_impl._prepared()
        warmed_ts = []
        for T in _dynamic_tile_warmup_tokens(E_res, TOPK, max_T):
            plan = experts_impl._plan(
                tokens=T, topk=TOPK, activation=layer.activation,
                apply_router_weight_on_input=apply_rw,
            )
            if plan.launch_plan.implementation != "dynamic":
                continue
            out_dtype = torch.float32 if (use_fp32 and plan.launch_plan.deterministic_output) else in_dtype
            x = torch.zeros((T, HID), dtype=in_dtype, device=device)
            out = torch.empty((T, HID), dtype=out_dtype, device=device)
            ids = torch.arange(TOPK, device=device, dtype=torch.int32).unsqueeze(0).expand(T, -1).contiguous()
            ids.remainder_(E_res)
            wts = torch.full((T, TOPK), 1.0 / TOPK, dtype=torch.float32, device=device)
            scratch = torch.empty((_b12x_scratch_nbytes(plan),), dtype=torch.uint8, device=device)
            _run_b12x_moe_plan(
                plan=plan, scratch=scratch, hidden_states=x, prepared=prepared,
                topk_weights=wts, topk_ids=ids, output=out,
                unit_scale_contract=experts_impl._quant_mode == "w4a16",
            )
            warmed_ts.append((T, plan.launch_plan.execution.tile_m, str(out_dtype).split('.')[-1]))
            del x, out, ids, wts, scratch
        S.warmed_dynamic.add(E_res)
        _log(f"dynamic b12x resident E={E_res} warmed all tiles: {warmed_ts}")

    # 2. Scratch pool E = sc.n (once per rank)
    if not S.warmed_scratch_dynamic and SCRATCH_SLOTS > 0 and S.I > 0 and S.rec > 0:
        sc = _scratch_pool(experts_impl, li, device)
        E_sc = int(sc.n)
        warmed_sc = []
        for T in _dynamic_tile_warmup_tokens(E_sc, TOPK, max_T):
            plan, (buf, tmp) = sc.plan(T, TOPK, _b12x_scratch_nbytes)
            if plan.launch_plan.implementation != "dynamic":
                continue
            det_fp32 = bool(use_fp32 and plan.launch_plan.deterministic_output)
            out = torch.empty((T, HID), dtype=torch.float32, device=device) if det_fp32 else tmp
            x = torch.zeros((T, HID), dtype=in_dtype, device=device)
            ids = torch.arange(TOPK, device=device, dtype=torch.int32).unsqueeze(0).expand(T, -1).contiguous()
            ids.remainder_(E_sc)
            wts = torch.full((T, TOPK), 1.0 / TOPK, dtype=torch.float32, device=device)
            _run_b12x_moe_plan(
                plan=plan, scratch=buf, hidden_states=x, prepared=sc.prepared,
                topk_weights=wts, topk_ids=ids, output=out,
                unit_scale_contract=False,
            )
            warmed_sc.append((T, plan.launch_plan.execution.tile_m, str(out.dtype).split('.')[-1]))
            del x, ids, wts
            if det_fp32:
                del out
        S.warmed_scratch_dynamic = True
        _log(f"dynamic b12x scratch E={E_sc} warmed all tiles: {warmed_sc}")


def on_warmup(experts_impl, layer, token_counts) -> None:
    """From B12xExperts.warmup_launches: compile the compact SiTU kernels for the decode token counts b12x warms up,
    on this layer's prepared weights, before any capture."""
    _patch_pcie_ipc_rebind()
    _patch_tail_tier2()
    li = getattr(experts_impl, "_moet_k31_layer", None)
    if li is None:
        return
    if li not in S.weights:
        with S.lock:
            _attach(experts_impl, li)
    if S.compact is None:
        S.compact = _Compact(S.weights[li].w13.device)
    done = []
    for T in sorted({int(c) for c in token_counts if 0 < int(c) <= COMPACT_MAX_TOKENS}):
        S.compact.prepare(T, S.weights[li])
        done.append(T)
    _log(f"compact SiTU kernels warmed up for token counts {done} (layer {li}, {S.weights[li].rows} slots)")
    if WARM_ALL_TILES:
        _warm_dynamic_all_tiles(experts_impl, layer, li, token_counts)


# ---------------------------------------------------------------------------------------------------------------
# calls above 8 tokens (prefill): b12x's planned path on the resident experts, the missing ones streamed
# ---------------------------------------------------------------------------------------------------------------
def on_apply(experts_impl, hidden_states: torch.Tensor, topk_ids: torch.Tensor, topk_weights: torch.Tensor):
    """Returns the ids the planned b12x run gets: remapped through the slot table (the kernels then stay inside the
    R-row weights; a missing pair is -1 = no route), which on_apply_end completes from the scratch pool."""
    li = getattr(experts_impl, "_moet_k31_layer", None)
    S.ctx.prefill = None
    if li is None:
        return topk_ids
    if not S.created:
        with S.lock:
            _create_tier_if_needed(hidden_states.device)
    if li not in S.weights:
        with S.lock:
            _attach(experts_impl, li)
    T = int(hidden_states.shape[0])
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(f"[moet-k31-cpu-tier] a {T}-token MoE call inside a CUDA graph capture: the hybrid computes missing "
                           f"experts in-graph only for up to {COMPACT_MAX_TOKENS} tokens per step (limit --max-num-seqs or the "
                           f"capture sizes)")
    if S.in_live_step and not S.step_had_prefill:
        S.step_had_prefill = True
        if S.need_prefill_sync and PREFILL_WARM > 0 and not DEBUG_PREFILL and (S.store is None or not S.store.tail):
            # Flush preceding decode step so all 8 TP ranks hold identical host mirrors and GPU slot tables before prefill warming
            cstream = torch.cuda.current_stream()
            cstream.synchronize()
            fast = None if DEBUG else S.manager.fast_step(S.tier)
            if fast is not None:
                pa, pc, n = fast
                S.kpi["pairs_all"] += pa
                S.kpi["pairs_cpu"] += pc
                S.kpi["promotions"] += n
            cstream.wait_stream(S.manager.copy)
            S.need_prefill_sync = False
    if T not in S.noncompact_reported:
        S.noncompact_reported.add(T)
        _log(f"{T}-token MoE call: b12x's planned path; missing experts "
             f"{'streamed through the scratch pool' if SCRATCH_SLOTS and S.layout is not None else 'NOT computed (no scratch pool)'}")
    S.ctx.prefill = (li, topk_ids)
    S.ctx.prefill_fast = False
    if S.prof is not None:
        S.prof.note_tokens(T)
        S.prof.enter("k31: planned run on the resident experts")
    table = S.pools[li].slot_table
    if (PREFILL_FAST_PLAN and SCRATCH_SLOTS and S.layout is not None
            and topk_ids.is_cuda and topk_ids.dtype == torch.int32 and topk_ids.is_contiguous()
            and hasattr(S.tier.ext, "prefill_remap_and_count")):
        sc = _scratch_pool(experts_impl, li, hidden_states.device)
        K = int(topk_ids.shape[1])
        if sc.res_rids is None or sc.res_rids.shape[0] < T or sc.res_rids.shape[1] != K:
            sc.res_rids = torch.empty((T, K), dtype=torch.int32, device=topk_ids.device)
        remapped = sc.res_rids[:T]
        S.tier.ext.prefill_remap_and_count(topk_ids, table, remapped, sc.counts_dev, sc.counts_host)
        sc.hist_ev.record(torch.cuda.current_stream())
        S.ctx.prefill_fast = True
        return remapped
    return torch.where(topk_ids >= 0, table[topk_ids.clamp(min=0).long()], topk_ids.new_full((), -1)).contiguous()

# [vllm-moet] k31 det prefill fp32
def _det_fp32_enabled() -> bool:
    return (
        PREFILL_FP32 >= 2
        and os.environ.get("B12X_DYNAMIC_DETERMINISTIC_OUTPUT", "0") not in ("", "0", "false", "False")
    )

def resident_output_buf(experts_impl, output: torch.Tensor) -> torch.Tensor:
    pf = getattr(S.ctx, "prefill", None)
    S.ctx.resident_acc = None
    if pf is None or not S.created or not _det_fp32_enabled() or not SCRATCH_SLOTS or S.layout is None:
        return output
    li, ids = pf
    T = int(ids.shape[0])
    sc = _scratch_pool(experts_impl, li, output.device)
    if sc.fp32_rounds is False:
        return output
    if sc.acc is None or sc.acc.shape[0] < T:
        sc.acc = None
        sc.acc = torch.empty(T, HID, dtype=torch.float32, device=output.device)
    S.ctx.resident_acc = sc.acc[:T]
    return S.ctx.resident_acc


class _Scratch:
    """One scratch pool for all layers: SCRATCH_SLOTS experts prepared by b12x (zeros at first), refilled per layer
    and round by stage_records (host -> device staging) + repack_batch (into the prepared storages)."""

    def __init__(self, experts_impl, layer, device: torch.device):
        from b12x.moe.fused_moe import _impl as b12x_impl

        n, ir = SCRATCH_SLOTS, S.I
        # [vllm-moet] k31 512k trellis+dcp+fp4idx: 2-stream ping-pong prefill streaming (2 x n//2 slots = SAME VRAM, overlaps HtoD+repack with MoE!)
        self.pipe = (os.environ.get('VLLM_MOET_K31_PREFILL_PIPE', '1') == '1' and n >= 64 and (S.store is None or not S.store.tail))
        n_half = (n // 2) if self.pipe else n
        self.n = n_half
        n_bufs = 2 if self.pipe else 1
        self.prepared_bufs = []
        self.weights_bufs = []
        self.pool_bufs = []
        self.staging_bufs = []
        self.table_bufs = []
        qc = experts_impl.quant_config
        saved = (qc._w1.scale, qc._w2.scale)
        try:
            for _bi in range(n_bufs):
                w1 = torch.zeros(n_half, 2 * ir, HID // 2, dtype=torch.uint8, device=device)
                w2 = torch.zeros(n_half, HID, ir // 2, dtype=torch.uint8, device=device)
                w1s = torch.zeros(n_half, 2 * ir, HID // 32, dtype=torch.uint8, device=device)
                w2s = torch.zeros(n_half, HID, ir // 32, dtype=torch.uint8, device=device)
                qc._w1.scale, qc._w2.scale = w1s, w2s
                prep = experts_impl._prepare_experts(w1=w1, w2=w2, activation=layer.activation,
                                                     params_dtype=experts_impl.moe_config.in_dtype)
                W = _Weights(b12x_impl._w4a8_prepared_dict(prep.representation_for('w4a8_mx')), n_half)
                self.prepared_bufs.append(prep)
                self.weights_bufs.append(W)
                self.pool_bufs.append(dict(w13=W.w13.view(n_half, -1), w13s=W.w13s.view(n_half, -1), w2=W.w2.view(n_half, -1), w2s=W.w2s.view(n_half, -1)))
                self.staging_bufs.append(torch.empty(n_half, S.rec, dtype=torch.uint8, device=device))
                self.table_bufs.append(torch.full((S.E,), -1, dtype=torch.int32, device=device))
        finally:
            qc._w1.scale, qc._w2.scale = saved
        self.prepared = self.prepared_bufs[0]
        self.weights = self.weights_bufs[0]
        self.pool = self.pool_bufs[0]
        self.staging = self.staging_bufs[0]
        self.table = self.table_bufs[0]
        self.stage_stream = torch.cuda.Stream(device=device) if self.pipe else None
        self.ready_ev = [torch.cuda.Event() for _ in range(2)] if self.pipe else None
        self.done_ev = [torch.cuda.Event() for _ in range(2)] if self.pipe else None
        if self.pipe:
            _cur_s = torch.cuda.current_stream(device=device)
            self.done_ev[0].record(_cur_s)
            self.done_ev[1].record(_cur_s)
        _is_cuda = (device.type == 'cuda')
        self.counts_dev = torch.empty(S.E, dtype=torch.int32, device=device)
        self.counts_host = torch.empty(S.E, dtype=torch.int32, pin_memory=_is_cuda)
        self.hist_ev = torch.cuda.Event() if _is_cuda else None
        self.res_rids = None
        self.round_rids = None
        self.rnd_host = torch.empty(n_half, dtype=torch.int64, pin_memory=_is_cuda)
        self.arange_dev = torch.arange(n_half, dtype=torch.int32, device=device)
        self.slots_prefix = [list(range(k)) for k in range(n_half + 1)]
        self.plans: dict = {}
        self.buf = None            # one b12x scratch for every token count (sized for the largest seen)
        self.out = None            # one output buffer [T_max, HID]
        self.acc = None            # PREFILL_FP32: the fp32 running sum [T_max, HID]
        self.out32 = None          # PREFILL_FP32=2: an fp32 output buffer [T_max, HID] for the rounds
        self.fp32_rounds = None    # PREFILL_FP32=2: None = not tried yet, True / False = b12x writes fp32 partial sums or not
        self.impl, self.activation = experts_impl, layer.activation
        self.rounds = self.experts_streamed = self.calls = 0
        self.pending: list = []    # (ev0, ev1, T, missing) of calls whose events may not have completed yet
        self.timed: dict = {}      # T -> [calls, ms, missing experts] of completed calls
        self.tail_last = None      # (layer, experts) whose resident records the last round pinned (store tail)

    def timing_summary(self) -> str:
        keep = []
        for ev0, ev1, T, n_missing in self.pending:
            if ev1.query():
                acc = self.timed.setdefault(T, [0, 0.0, 0])
                acc[0] += 1
                acc[1] += ev0.elapsed_time(ev1)
                acc[2] += n_missing
            else:
                keep.append((ev0, ev1, T, n_missing))
        self.pending = keep[-64:]
        if not self.timed:
            return ""
        parts = [f"T {T}: {c} calls, {ms / c:.1f} ms per call, {ms / max(1, nm):.2f} ms per missing expert"
                 for T, (c, ms, nm) in sorted(self.timed.items())]
        return "; streaming (stage + repack + extra runs): " + " | ".join(parts)

    def plan(self, T: int, K: int, nbytes_fn):
        """b12x's plan for T tokens on the scratch pool, and one scratch + output buffer shared by all token counts."""
        key = (T, K)
        if key not in self.plans:
            from vllm.model_executor.layers.fused_moe.b12x import _require_b12x_fused_moe
            fused_moe = _require_b12x_fused_moe()
            limit, alpha, beta = self.impl._swiglu_params(self.activation)
            self.plans[key] = fused_moe.plan(fused_moe.Caps(
                max_tokens=max(T, 1), num_topk=K, device=self.prepared.w1_fp4.device, weight_plan=self.prepared.plan,
                core_token_counts=(max(T, 1),), route_num_experts=0, quant_mode=self.impl._quant_mode,
                apply_router_weight_on_input=False, swiglu_limit=limit, swiglu_alpha=alpha, swiglu_beta=beta, frozen=True))
        plan = self.plans[key]
        need = int(nbytes_fn(plan))
        dev = self.prepared.w1_fp4.device
        if self.buf is None or self.buf.numel() < need:
            self.buf = None
            self.buf = torch.empty(need, dtype=torch.uint8, device=dev)
        if self.out is None or self.out.shape[0] < T:
            self.out = None
            self.out = torch.empty(T, HID, dtype=self.impl.moe_config.in_dtype, device=dev)
        return plan, (self.buf, self.out[:T])


def _scratch_pool(experts_impl, li: int, device: torch.device):
    with S.lock:
        if S.scratch is None:
            S.scratch = _Scratch(experts_impl, S.layer_modules[li], device)
            _log(f"scratch pool: {SCRATCH_SLOTS} slots ({SCRATCH_SLOTS * S.rec / 2**20:.0f} MiB staging + pool)")
    return S.scratch


def _stage_and_repack(sc: _Scratch, ptrs: list) -> None:
    """Records ptrs[i] -> scratch slot i: host -> device staging, then the batched repack (<= 256 per launch)."""
    ext, lay = S.tier.ext, S.layout
    ext.stage_records(sc.staging, ptrs)
    for c0 in range(0, len(ptrs), 256):
        slots = list(range(c0, min(len(ptrs), c0 + 256)))
        ext.repack_batch(sc.staging[c0:c0 + len(slots)], lay["w13"], lay["w13s"], lay["w2"], lay["w2s"],
                         sc.pool["w13"], sc.pool["w13s"], sc.pool["w2"], sc.pool["w2s"], slots)


def _round_ptrs(sc: _Scratch, li: int, rnd: list) -> list:
    """The host pointers a round's H2D reads from. Store tail: the previous round's copies are through (host sync),
    its pins dropped, then this round's resident records pinned and its cold ones read into the prefill arena."""
    if S.store is None or not S.store.tail:
        return [_record_ptr(li, e) for e in rnd]
    torch.cuda.current_stream().synchronize()
    if sc.tail_last is not None:
        S.tier.prefill_release(*sc.tail_last)
    ptrs = S.tier.prefill_fetch(li, rnd, 0, nthreads=STORE_NVME_QD)
    sc.tail_last = (li, list(rnd))
    return ptrs


def _missing_experts(li: int, ids: torch.Tensor):
    """The call's missing experts (host list, sorted) and the valid mask - one host sync."""
    valid = ids >= 0
    missing_mask = valid & (S.pools[li].slot_table[ids.clamp(min=0).long()] < 0)
    return valid, torch.unique(ids[missing_mask]).tolist()


def _scratch_ids(sc: _Scratch, ids: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """The ids of a run on the scratch pool: expert -> its index in the round, -1 for the pairs it does not hold."""
    return torch.where(valid, sc.table[ids.clamp(min=0).long()], ids.new_full((), -1)).contiguous()


def _round_fp32(sc: _Scratch, run_plan, plan, buf, hidden_states, weights, rids, tmp, T: int):
    """One streamed round with the partial sum written by b12x as fp32, if it does that: -> the fp32 partial sum, or
    `tmp` (bf16) after an ordinary run. The first fp32 round is checked against the bf16 run of the same round: every
    element must be the bf16 value's neighbour (a host sync, once)."""
    if sc.out32 is None or sc.out32.shape[0] < T:
        sc.out32 = None
        sc.out32 = torch.empty(T, HID, dtype=torch.float32, device=tmp.device)
    o32 = sc.out32[:T]
    kw = dict(plan=plan, scratch=buf, hidden_states=hidden_states, prepared=sc.prepared, topk_weights=weights, topk_ids=rids,
              unit_scale_contract=False)
    try:
        run_plan(output=o32, **kw)
    except (RuntimeError, ValueError, TypeError, AssertionError) as ex:
        sc.fp32_rounds = False
        _log(f"PREFILL_FP32=2: b12x does not write an fp32 partial sum here ({type(ex).__name__}: {str(ex)[:160]}); the rounds' "
             f"bf16 partial sums are added in fp32")
        run_plan(output=tmp, **kw)
        return tmp
    if sc.fp32_rounds is None:
        run_plan(output=tmp, **kw)
        t32 = tmp.to(torch.float32)
        scale = float(t32.abs().max())
        worst = float((o32 - t32).abs().max())
        sc.fp32_rounds = bool(torch.isfinite(o32).all()) and worst <= scale * 2.0 ** -8
        _log(f"PREFILL_FP32=2: b12x's fp32 partial sum against its bf16 one on the first round: largest difference {worst:.3e} at "
             f"magnitude {scale:.3e} -> {'used' if sc.fp32_rounds else 'NOT used (the bf16 partial sums are added in fp32)'}")
        if not sc.fp32_rounds:
            return tmp
    return o32


def on_apply_end(experts_impl, hidden_states: torch.Tensor, topk_weights: torch.Tensor, output: torch.Tensor,
                 run_plan, scratch_nbytes) -> None:
    """After the planned b12x run of a call above 8 tokens: its missing experts in rounds of SCRATCH slots - records
    staged from the store, repacked into the scratch pool, one more planned run on the ids remapped to the scratch
    slots (every other pair -1), the result added to the output. Eager path: host syncs allowed."""
    pf = getattr(S.ctx, "prefill", None)
    S.ctx.prefill = None
    if pf is not None and S.prof is not None:
        S.prof.exit()
    if pf is None or not S.created:
        return
    li, ids = pf
    if DUMP_DIR:
        _dump_call(li, hidden_states, ids, topk_weights, output)
    if CAPTURE_DIR and _rank() == 0 and not S.capture_failed:
        try:
            _capture(li, hidden_states, ids, topk_weights, int(S.pools[li].slot_table.shape[0]))
        except Exception as e:   # the capture must never take the engine down: it stops and says so
            S.capture_failed = True
            _log(f"capture: FAILED at hybrid layer {li} ({type(e).__name__}: {e}); nothing more is recorded")
            try:
                with open(os.path.join(CAPTURE_DIR, "error"), "w") as f:
                    f.write(f"hybrid layer {li}: {type(e).__name__}: {e}\n")
            except OSError:
                pass
    if not SCRATCH_SLOTS or S.layout is None:
        return
    T, K = ids.shape
    sc = _scratch_pool(experts_impl, li, hidden_states.device)
    do_warm = (S.in_live_step and PREFILL_WARM > 0 and not DEBUG_PREFILL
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
        plan_w = S.manager.prefill_warm_plan(S.tier, li, pc, PREFILL_WARM)
        if plan_w is not None and plan_w[1]:
            w_victims, w_experts, w_slots = plan_w
            warm_map = {int(e): int(s) for e, s in zip(w_experts, w_slots)}
    else:
        valid, missing = _missing_experts(li, ids)
    sc.calls += 1
    res_acc = getattr(S.ctx, "resident_acc", None)
    S.ctx.resident_acc = None
    if not missing:
        if res_acc is not None:
            output.copy_(res_acc)
        return
    lost = [e for e in missing if not _has_record(li, e)]
    if lost:   # neither in a slot nor in the store: the output would silently miss these experts
        raise RuntimeError(f"[moet-k31-cpu-tier] layer {li}: experts {lost[:8]} are not resident and have no record")
    plan, (buf, tmp) = sc.plan(T, K, scratch_nbytes)
    rounds = [missing[r0:r0 + sc.n] for r0 in range(0, len(missing), sc.n)]
    use_pipe = sc.pipe and (len(rounds) > 1 or (fast_plan and len(rounds) == 1))
    cstream = torch.cuda.current_stream()
    ext, lay = S.tier.ext, S.layout
    def _stage_into(bi, rnd_e):
        ptrs = [_record_ptr(li, e) for e in rnd_e]
        stg = sc.staging_bufs[bi]
        pl = sc.pool_bufs[bi]
        ext.stage_records(stg, ptrs)
        slots = sc.slots_prefix[len(ptrs)]
        ext.repack_batch(stg[:len(ptrs)], lay['w13'], lay['w13s'], lay['w2'], lay['w2s'],
                         pl['w13'], pl['w13s'], pl['w2'], pl['w2s'], slots)
    if use_pipe:
        sstream = sc.stage_stream
        if not fast_plan:
            sc.done_ev[0].record(cstream)
            sc.done_ev[1].record(cstream)
        # Kick off Round 0 H2D immediately on stage_stream (waits only on prior layer's done_ev[0],
        # NOT on this layer's resident MoE -> overlaps Round 0 + Round 1 H2D with resident MoE!)
        with torch.cuda.stream(sstream):
            sstream.wait_event(sc.done_ev[0])
            _stage_into(0, rounds[0])
            sc.ready_ev[0].record(sstream)
    weights = (topk_weights if topk_weights.dtype == torch.float32 else topk_weights.to(torch.float32)).contiguous()
    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ev0.record()
    prof = S.prof
    acc = None
    if PREFILL_FP32:
        if res_acc is not None:
            acc = res_acc
        else:
            if sc.acc is None or sc.acc.shape[0] < T:
                sc.acc = None
                sc.acc = torch.empty(T, HID, dtype=torch.float32, device=output.device)
            acc = sc.acc[:T]
            acc.copy_(output)
    P_warm = S.pools[li] if warm_map else None
    if warm_map:
        vic_list = [int(v) for v in w_victims if v >= 0]
        if vic_list:
            ext.table_write_many(P_warm.slot_table, vic_list, [-1] * len(vic_list))
    use_scratch_remap = bool(
        PREFILL_FAST_PLAN and ids.is_cuda and ids.dtype == torch.int32
        and ids.is_contiguous() and hasattr(ext, "scratch_remap")
    )
    if use_scratch_remap:
        if sc.round_rids is None or sc.round_rids.shape[0] < T or sc.round_rids.shape[1] != K:
            sc.round_rids = torch.empty((T, K), dtype=torch.int32, device=ids.device)
    def _round_rids(bi, rnd_e):
        nonlocal valid
        if use_scratch_remap and len(rnd_e) <= 256:
            r = sc.round_rids[:T]
            ext.scratch_remap(ids, r, S.E, rnd_e)
            return r
        tbl = sc.table_bufs[bi] if bi is not None else sc.table
        tbl.fill_(-1)
        k_r = len(rnd_e)
        if PREFILL_FAST_PLAN:
            if sc.rnd_host.numel() < k_r:
                sc.rnd_host = torch.empty(k_r, dtype=torch.int64, pin_memory=(ids.device.type == 'cuda'))
                sc.arange_dev = torch.arange(k_r, dtype=torch.int32, device=ids.device)
            sc.rnd_host[:k_r].copy_(torch.as_tensor(rnd_e, dtype=torch.int64))
            tbl[sc.rnd_host[:k_r].to(ids.device, non_blocking=True)] = sc.arange_dev[:k_r]
        else:
            tbl[torch.tensor(rnd_e, dtype=torch.long, device=ids.device)] = torch.arange(k_r, dtype=torch.int32, device=ids.device)
        if valid is None:
            valid = ids >= 0
        return torch.where(valid, tbl[ids.clamp(min=0).long()], ids.new_full((), -1)).contiguous()
    if use_pipe:
        for r_i, rnd in enumerate(rounds):
            bi = r_i & 1
            if r_i + 1 < len(rounds):
                nbi = (r_i + 1) & 1
                with torch.cuda.stream(sstream):
                    sstream.wait_event(sc.done_ev[nbi])
                    _stage_into(nbi, rounds[r_i + 1])
                    sc.ready_ev[nbi].record(sstream)
            cstream.wait_event(sc.ready_ev[bi])
            rids = _round_rids(bi, rnd)
            part = tmp
            if PREFILL_FP32 >= 2 and sc.fp32_rounds is not False:
                sc.prepared = sc.prepared_bufs[bi]
                part = _round_fp32(sc, run_plan, plan, buf, hidden_states, weights, rids, tmp, T)
            else:
                run_plan(plan=plan, scratch=buf, hidden_states=hidden_states, prepared=sc.prepared_bufs[bi], topk_weights=weights,
                         topk_ids=rids, output=tmp, unit_scale_contract=False)
            if warm_map:
                src_s = [idx for idx, e in enumerate(rnd) if e in warm_map]
                if src_s:
                    dst_s = [warm_map[rnd[idx]] for idx in src_s]
                    pl = sc.pool_bufs[bi]
                    ext.copy_slots_d2d(
                        pl["w13"], pl["w13s"], pl["w2"], pl["w2s"],
                        P_warm.pool["w13"], P_warm.pool["w13s"], P_warm.pool["w2"], P_warm.pool["w2s"],
                        src_s, dst_s,
                    )
            sc.done_ev[bi].record(cstream)
            if acc is None:
                output.add_(tmp)
            else:
                acc.add_(part)
    else:
        for rnd in rounds:
            if prof is not None:
                prof.enter("k31: stage + repack of streamed experts")
            _stage_and_repack(sc, _round_ptrs(sc, li, rnd))
            if prof is not None:
                prof.exit()
                prof.enter("k31: extra run on streamed experts")
            rids = _round_rids(None, rnd)
            part = tmp
            if PREFILL_FP32 >= 2 and sc.fp32_rounds is not False:
                part = _round_fp32(sc, run_plan, plan, buf, hidden_states, weights, rids, tmp, T)
            else:
                run_plan(plan=plan, scratch=buf, hidden_states=hidden_states, prepared=sc.prepared, topk_weights=weights,
                         topk_ids=rids, output=tmp, unit_scale_contract=False)
            if warm_map:
                src_s = [idx for idx, e in enumerate(rnd) if e in warm_map]
                if src_s:
                    dst_s = [warm_map[rnd[idx]] for idx in src_s]
                    ext.copy_slots_d2d(
                        sc.pool["w13"], sc.pool["w13s"], sc.pool["w2"], sc.pool["w2s"],
                        P_warm.pool["w13"], P_warm.pool["w13s"], P_warm.pool["w2"], P_warm.pool["w2s"],
                        src_s, dst_s,
                    )
            if acc is None:
                output.add_(tmp)
            else:
                acc.add_(part)
            if prof is not None:
                prof.exit()
        if sc.done_ev is not None:
            sc.done_ev[0].record(cstream)
            sc.done_ev[1].record(cstream)
    if warm_map:
        S.tier.ext.table_write_many(P_warm.slot_table, w_experts, w_slots)
    if acc is not None:
        output.copy_(acc)
    sc.rounds += len(rounds)
    sc.experts_streamed += len(missing)
    ev1.record()
    sc.pending.append((ev0, ev1, T, len(missing)))
    if sc.calls <= 3 or sc.calls % 200 == 0:
        _log(f"prefill call {sc.calls} (layer {li}, {T} tokens): {len(missing)} missing experts in {len(rounds)} rounds; totals "
             f"{sc.experts_streamed} experts / {sc.rounds} rounds{sc.timing_summary()}")
    if DEBUG_PREFILL:
        _debug_prefill_reference(sc, li, ids, (ids >= 0) if valid is None else valid, weights, hidden_states, output, run_plan, plan, buf, T)


# ---------------------------------------------------------------------------------------------------------------
# debug references (eager only; host syncs)
# ---------------------------------------------------------------------------------------------------------------
def _dump_call(li: int, hidden_states, ids, topk_weights, output) -> None:
    """The first DUMP_MAX MoE calls of this rank: hidden states, the router's ids / weights, the rank's partial output."""
    n = S.kpi.get("dumped", 0)
    if n >= DUMP_MAX:
        return
    S.kpi["dumped"] = n + 1
    os.makedirs(DUMP_DIR, exist_ok=True)
    torch.cuda.synchronize()
    torch.save(dict(call=n, step=S.step, layer=li, T=int(hidden_states.shape[0]), x=hidden_states.detach().float().cpu(),
                    ids=ids.detach().cpu(), w=topk_weights.detach().float().cpu(), out=output.detach().float().cpu(),
                    slots=S.pools[li].slot_table.detach().cpu()),
               os.path.join(DUMP_DIR, f"rank{_rank()}_{n:04d}.pt"))


def _capture_write(li: int) -> None:
    c = S.capture[li]
    nn = (S.layers[li].model_layer if li < len(S.layers) else li + 1) - 1
    os.makedirs(CAPTURE_DIR, exist_ok=True)
    width = int(c["H"].shape[0])
    rows = torch.cat(c["rows"]) if c["rows"] else torch.zeros(0, width, dtype=torch.float16)
    files = [(f"H_layer{nn:02d}.pt", {"H": c["H"].to(torch.float32), "count": int(c["count"])}),
             (f"x_layer{nn:02d}.pt", rows)]
    r = c["r"]
    if r is not None:
        k = int(r["k"])
        files.append((f"r_layer{nn:02d}.pt", dict(
            ids=torch.cat(r["ids"]) if r["ids"] else torch.zeros(0, k, dtype=torch.int16),
            w=torch.cat(r["w"]) if r["w"] else torch.zeros(0, k, dtype=torch.float16),
            tokens=r["tokens"].clone(), w2=r["w2"].clone(), m1=r["m1"].clone(), m2=r["m2"].clone(), s1=r["s1"].clone(),
            big=torch.cat(r["big"]) if r["big"] else torch.zeros(0, width, dtype=torch.float32),
            big_count=int(r["big_count"]), big_energy=float(r["big_energy"]), energy=float(r["energy"]),
            big_factor=CAPTURE_BIG, count=int(c["count"]))))
    for name, obj in files:
        tmp = os.path.join(CAPTURE_DIR, name + ".tmp")
        torch.save(obj, tmp)
        os.replace(tmp, os.path.join(CAPTURE_DIR, name))
    c["written"] += 1
    _log(f"capture: hybrid layer {li} (model layer {nn + 1}) written: {c['count']} tokens, {int(rows.shape[0])} rows, "
         f"width {width}" + (f"; {int(r['big_count'])} big rows hold {100 * r['big_energy'] / max(r['energy'], 1e-30):.2f} % "
                             f"of the energy; experts with routed tokens: {int((r['tokens'] > 0).sum())} of "
                             f"{int(r['tokens'].numel())}" if r is not None else ""))


def _capture(li: int, x: torch.Tensor, ids: torch.Tensor | None = None, weights: torch.Tensor | None = None,
             experts: int = 0) -> None:
    """CAPTURE_DIR: of one call above 8 tokens - the Hessian of the experts' input, a strided sample of its rows and,
    given the router's ids [T, K] and weights [T, K] over `experts` experts, what r_layer<NN>.pt holds (see the
    switch's description)."""
    T, width = int(x.shape[0]), int(x.shape[1])
    if not S.capture_on:
        if li != 0 or not os.path.exists(os.path.join(CAPTURE_DIR, "begin")):
            return
        S.capture_on = True
        _log(f"capture: begins with a call of {T} tokens (width {width}); every {CAPTURE_STRIDE}th row kept, at most "
             f"{CAPTURE_ROWS} per layer" + (f"; routes over {experts} experts" if ids is not None else "")
             + (f"; every row of model layers {sorted(CAPTURE_FULL)}" if CAPTURE_FULL else ""))
    flush = os.path.join(CAPTURE_DIR, "flush")
    if li == 0 and S.capture and os.path.exists(flush):     # before this call is added: every layer has seen the same calls
        for l in sorted(S.capture):
            _capture_write(l)
        os.replace(flush, os.path.join(CAPTURE_DIR, "flushed"))
    c = S.capture.get(li)
    if c is None:
        full = (S.layers[li].model_layer if li < len(S.layers) else li + 1) in CAPTURE_FULL
        c = S.capture[li] = dict(H=torch.zeros(width, width, dtype=torch.float64), count=0, rows=[], kept=0, phase=0,
                                 written=0, r=None, stride=1 if full else CAPTURE_STRIDE, cap=1 << 62 if full else CAPTURE_ROWS)
        if ids is not None:
            c["r"] = dict(k=int(ids.shape[1]), ids=[], w=[], tokens=torch.zeros(experts, dtype=torch.int64),
                          w2=torch.zeros(experts, dtype=torch.float64), m1=torch.zeros(experts, width),
                          m2=torch.zeros(experts, width), s1=torch.zeros(width, dtype=torch.float64), big=[], big_kept=0,
                          big_count=0, big_energy=0.0, energy=0.0)
    xf = x.detach().float()
    c["H"] += (xf.T @ xf).cpu().double()
    idx = None
    if c["kept"] < c["cap"]:
        idx = torch.arange(c["phase"], T, c["stride"], device=x.device)[:c["cap"] - c["kept"]]
        if idx.numel():
            c["rows"].append(x.detach()[idx].to(torch.float16).cpu())
            c["kept"] += int(idx.numel())
    r = c["r"]
    if r is not None and ids is not None:
        valid = ids >= 0
        col = ids.clamp(min=0).long()
        wf = weights.detach().float() * valid
        if idx is not None and idx.numel():
            r["ids"].append(ids[idx].to(torch.int16).cpu())
            r["w"].append(wf[idx].to(torch.float16).cpu())
        hit = torch.zeros(T, experts, device=x.device).scatter_add_(1, col, valid.float())
        w2 = torch.zeros(T, experts, device=x.device).scatter_add_(1, col, wf * wf)
        x2 = xf * xf
        r["tokens"] += hit.sum(0).round().long().cpu()
        r["w2"] += w2.sum(0).double().cpu()
        r["m1"] += (w2.T @ xf).cpu()
        r["m2"] += (w2.T @ x2).cpu()
        r["s1"] += xf.sum(0).double().cpu()
        n2 = x2.sum(1)
        big = n2 > CAPTURE_BIG * n2.median()
        r["energy"] += float(n2.double().sum())
        nb = int(big.sum())
        if nb:
            r["big_count"] += nb
            r["big_energy"] += float(n2[big].double().sum())
            if r["big_kept"] < CAPTURE_BIG_ROWS:
                take = xf[big][:CAPTURE_BIG_ROWS - r["big_kept"]].cpu()
                r["big"].append(take)
                r["big_kept"] += int(take.shape[0])
    c["phase"] = (c["phase"] - T) % c["stride"]         # the stride runs on across calls
    c["count"] += T
    if CAPTURE_TOKENS and c["count"] >= CAPTURE_TOKENS and not c["written"]:
        _capture_write(li)


def _copy_pool_rows(sc: _Scratch, P, s: int, j: int) -> None:
    """The layer pool's prepared rows of slot s into scratch slot j (an expert that has no record)."""
    for name in NAMES:
        sc.pool[name][j].copy_(P.pool[name][s])


def _stage_routed(sc: _Scratch, li: int, routed: list):
    """Every routed expert of a call into the scratch pool: from its record, or - a static resident without one -
    from the layer's pool rows. Returns (the experts in scratch order, a release callable) or (None, None)."""
    P = S.pools[li]
    from_store = [e for e in routed if _has_record(li, e)]
    from_pool = [e for e in routed if not _has_record(li, e)]
    release = lambda: None   # noqa: E731
    S.manager.copy.synchronize()   # promotions in flight: the slot table and the pool rows consistent before reading
    torch.cuda.synchronize()
    if from_store:
        try:
            ptrs, release = _acquire_records(li, from_store)
        except RuntimeError:   # the store tail cannot pin that many records of one layer at once
            return None, None
        _stage_and_repack(sc, ptrs)
    if from_pool:
        if not P.pool:
            release()
            return None, None
        table = P.slot_table.cpu().numpy()
        for j, e in enumerate(from_pool, start=len(from_store)):
            if int(table[e]) < 0:
                release()
                return None, None
            _copy_pool_rows(sc, P, int(table[e]), j)
    order = from_store + from_pool
    sc.table.fill_(-1)
    sc.table[torch.tensor(order, dtype=torch.long, device=sc.table.device)] = torch.arange(len(order), dtype=torch.int32, device=sc.table.device)
    if sc.done_ev is not None and sc.table.is_cuda:
        _cs = torch.cuda.current_stream()
        sc.done_ev[0].record(_cs)
        sc.done_ev[1].record(_cs)
    return order, release


def _debug_compact_reference(experts_impl, li: int, hidden_states, topk_ids, topk_weights, output, hyb_rows, gpu_ids) -> None:
    """The compact call just made, once more with EVERY routed expert in the scratch pool and no tier: the
    all-resident reference of this boot for this layer and step. Compared bit for bit: the route rows per pair (the
    GPU's for the resident pairs, the host's injected rows for the missing ones) and the layer output."""
    k = S.kpi
    if not SCRATCH_SLOTS or S.layout is None:
        if not k.get("dc_off_reported"):
            k["dc_off_reported"] = True
            _log("DEBUG compact: no scratch pool or no layout tables; check skipped")
        return
    T = int(hidden_states.shape[0])
    sc = _scratch_pool(experts_impl, li, hidden_states.device)
    torch.cuda.synchronize()
    ids_h = topk_ids.cpu().numpy().reshape(-1)
    gpu_h = gpu_ids.cpu().numpy().reshape(-1)        # what the compact kernel ran: the slot, or -1 = the host's pair
    routed = sorted(set(int(e) for e in ids_h if e >= 0))
    if len(routed) > sc.n:
        _log(f"DEBUG compact layer {li}: {len(routed)} routed experts > {sc.n} scratch slots; check skipped")
        return
    order, release = _stage_routed(sc, li, routed)
    if order is None:
        k["dc_skipped"] = k.get("dc_skipped", 0) + 1
        if k["dc_skipped"] <= 3:
            _log(f"DEBUG compact layer {li}: the {len(routed)} routed experts could not all be staged (a record that the store "
                 f"tail cannot pin now, or an expert with neither a record nor a slot); check skipped")
        return
    valid = topk_ids >= 0
    rids = _scratch_ids(sc, topk_ids, valid)
    C = S.compact
    C.prepare(T, sc.weights)
    ref_rows = C.launch(T, hidden_states, rids, topk_weights, sc.weights)
    ref = torch.empty_like(output)
    C.reduce(ref_rows, ref, T, topk_ids)
    torch.cuda.synchronize()
    release()
    n_pairs = T * TOPK
    valid_h = ids_h >= 0
    is_gpu, is_cpu = valid_h & (gpu_h >= 0), valid_h & (gpu_h < 0)
    out_eq = bool(torch.equal(output.view(torch.int16), ref.view(torch.int16)))
    diff = (hyb_rows[:n_pairs].view(torch.int16) != ref_rows[:n_pairs].view(torch.int16)).any(dim=1).cpu().numpy()
    bad_gpu, bad_cpu = int((diff & is_gpu).sum()), int((diff & is_cpu).sum())
    for key, v in (("dc_calls", 1), ("dc_cpu_pairs", int(is_cpu.sum())), ("dc_gpu_pairs", int(is_gpu.sum())),
                   ("dc_bad_out", 0 if out_eq else 1), ("dc_bad_rows_gpu", bad_gpu), ("dc_bad_rows_cpu", bad_cpu)):
        k[key] = k.get(key, 0) + v
    seen = k.setdefault("dc_seen", {})
    first = seen.get(li, 0)
    seen[li] = first + 1
    bad = (not out_eq) or bad_gpu or bad_cpu
    if bad or first < 2:
        d_out = (output.float() - ref.float()).abs()
        _log(f"DEBUG compact layer {li} step {S.step} T {T}: {int(valid_h.sum())} pairs, {len(routed)} experts; rows differing: "
             f"gpu {bad_gpu} of {int(is_gpu.sum())}, cpu {bad_cpu} of {int(is_cpu.sum())}; output == reference: {out_eq} (max |d| "
             f"{d_out.max().item():.3e}, |ref| max {ref.float().abs().max().item():.3e}){'  <-- MISMATCH' if bad else ''}")


def _debug_compact_summary() -> str:
    k = S.kpi
    if not k.get("dc_calls") and not k.get("dc_skipped"):
        return ""
    for key in ("dc_calls", "dc_gpu_pairs", "dc_cpu_pairs", "dc_bad_out", "dc_bad_rows_gpu", "dc_bad_rows_cpu"):
        k.setdefault(key, 0)
    return (f"; compact check: {k['dc_calls']} calls ({k.get('dc_skipped', 0)} skipped), pairs gpu {k['dc_gpu_pairs']} cpu "
            f"{k['dc_cpu_pairs']}; mismatches: outputs {k['dc_bad_out']}, rows gpu {k['dc_bad_rows_gpu']} cpu {k['dc_bad_rows_cpu']}")


def _debug_prefill_reference(sc, li, ids, valid, weights, hidden_states, output, run_plan, plan, buf, T) -> None:
    """The same call with EVERY routed expert in the scratch pool in one planned run (twice, for the kernel's own
    run-to-run noise): the hybrid output (resident run + streamed rounds) against it."""
    routed = [int(e) for e in torch.unique(ids[valid]).tolist()]
    if len(routed) > sc.n:
        _log(f"DEBUG prefill layer {li}: {len(routed)} routed experts > {sc.n} scratch slots; reference skipped")
        return
    order, release = _stage_routed(sc, li, routed)
    if order is None:
        _log(f"DEBUG prefill layer {li}: a routed expert has neither a record nor an attached pool slot; reference skipped")
        return
    rids = _scratch_ids(sc, ids, valid)
    ref, ref2 = torch.empty_like(output), torch.empty_like(output)
    for dst in (ref, ref2):
        run_plan(plan=plan, scratch=buf, hidden_states=hidden_states, prepared=sc.prepared, topk_weights=weights, topk_ids=rids,
                 output=dst, unit_scale_contract=False)
    torch.cuda.synchronize()
    release()
    o, r, r2 = output.float(), ref.float(), ref2.float()
    d = (o - r).abs()
    _log(f"DEBUG prefill layer {li} T {T}: {len(routed)} routed experts; hybrid vs all-in-one-run reference: max |d| "
         f"{d.max().item():.3e} (rel {(d.max() / r.abs().max().clamp(min=1e-20)).item():.2e}), elements differing "
         f"{(d > 0).float().mean().item():.4f}, reference run-to-run max |d| {(r - r2).abs().max().item():.3e}")


# ---------------------------------------------------------------------------------------------------------------
# called around the model runner's execute_model (every live forward: eager or a graph replay)
# ---------------------------------------------------------------------------------------------------------------
def _profile():
    """The step profile (PROFILE=1), installed at the first step it is asked for."""
    if S.prof is None:
        from k31_step_profile import StepProfile

        def log(msg: str) -> None:
            if _rank() in PROFILE_LOG_RANKS:
                _log(msg)

        S.prof = StepProfile(log, min_tokens=COMPACT_MAX_TOKENS + 1, decode_every=PROFILE_DECODE_EVERY)
        S.prof.install()
    return S.prof


def runner_before_step() -> None:
    if torch.cuda.is_current_stream_capturing():
        return
    S.in_live_step = True
    S.step_had_prefill = False
    if not S.created:
        return
    sc = S.scratch
    if sc is not None and sc.tail_last is not None:   # pins of a prefill's last round never outlive it
        torch.cuda.current_stream().synchronize()
        S.tier.prefill_release(*sc.tail_last)
        sc.tail_last = None
    S.manager.before_launch()
    if PROFILE:
        _profile().begin()
    if (KERNEL_WINDOW_STEPS > 0 or KERNEL_WINDOW_FILE) and _rank() in PROFILE_LOG_RANKS:
        from k31_step_profile import KernelWindow
        if KERNEL_WINDOW_FILE:
            try:
                mtime = os.stat(KERNEL_WINDOW_FILE).st_mtime_ns
            except OSError:
                mtime = 0
            if mtime and mtime != S.kernel_window_mtime:
                S.kernel_window_mtime = mtime
                S.kernel_window = KernelWindow(_log, 20, KERNEL_WINDOW_STEPS or 40)
        elif S.kernel_window is None:
            S.kernel_window = KernelWindow(_log, KERNEL_WINDOW_AFTER, KERNEL_WINDOW_STEPS)
        if S.kernel_window is not None:
            S.kernel_window.before_step()


def _hash_step() -> None:
    """HASH_FILE: this step's checksum tables into the ring; the ring to the file when the trigger changed."""
    h = S.hash.cpu().tolist()
    S.hash_ring.append((S.step, S.hash_tokens, h[0], h[1]))
    if len(S.hash_ring) > 600:
        del S.hash_ring[:len(S.hash_ring) - 600]
    try:
        mtime = os.stat(HASH_FILE).st_mtime_ns
    except OSError:
        return
    if mtime != S.hash_mtime:
        S.hash_mtime = mtime
        import json
        path = f"{HASH_FILE}.rank{_rank()}.json"
        with open(path, "w") as f:
            json.dump(dict(rank=_rank(), steps=S.hash_ring), f)
        _log(f"HASH_FILE: {len(S.hash_ring)} steps written to {path}")


def runner_after_step() -> None:
    if torch.cuda.is_current_stream_capturing():
        return
    S.in_live_step = False
    if not S.created:
        return
    if not S.step_had_prefill:
        S.need_prefill_sync = True
    if S.prof is not None:
        S.prof.end()
    if S.kernel_window is not None:
        S.kernel_window.after_step()
    if HASH_FILE and S.hash is not None and _rank() in PROFILE_LOG_RANKS:
        _hash_step()
    t_hook = time.perf_counter()
    S.step += 1
    err = S.tier.error()
    if err:
        raise RuntimeError(f"[moet-k31-cpu-tier] the CPU tier failed closed (error word {err}, totals {S.tier.totals()})")
    fast = None if DEBUG else S.manager.fast_step(S.tier)
    if fast is not None:
        pa, pc, n = fast
        S.kpi["pairs_all"] += pa
        S.kpi["pairs_cpu"] += pc
        S.kpi["promotions"] += n
    else:
        uses = S.tier.uses()
        S.manager.note_uses(uses)
        misses = S.tier.misses()
        n = S.manager.after_launch(misses)
        S.kpi["pairs_all"] += sum(int((ids >= 0).sum()) for _, _, ids in uses)
        S.kpi["pairs_cpu"] += int(misses[:, 3].sum()) if len(misses) else 0
        S.kpi["promotions"] += n
        if DEBUG and n:
            _debug_check_promotions()
    S.kpi["hook_s"] = S.kpi.get("hook_s", 0.0) + (time.perf_counter() - t_hook)
    if LOG and (S.step % LOG_EVERY == 0 or S.step <= 3):
        _log_kpis()


def _log_kpis() -> None:
    tot = S.tier.totals()
    now = time.time()
    d_busy = tot["busy_ns"] - S.kpi["busy_ns"]
    d_steps = max(1, tot["steps"] - S.kpi["tier_steps"])
    hit = 1.0 - S.kpi["pairs_cpu"] / max(1, S.kpi["pairs_all"])
    detail = ""
    try:
        kp = S.tier.kpis(cap=4096)
        kp = kp[kp[:, 0] > S.kpi.get("last_kpi_step", -1)] if len(kp) else kp
        served = kp[kp[:, 2] > 0] if len(kp) else kp
        if len(served):
            comp = (served[:, 6] - served[:, 5]) / 1e3
            pe = served[:, 3]
            detail = (f"; per served layer: pairs {served[:, 2].mean():.1f} experts {pe.mean():.1f} compute "
                      f"{np.median(comp):.0f}/{np.percentile(comp, 90):.0f}/{comp.max():.0f} us (med/p90/max), "
                      f"{comp.sum() / max(1, pe.sum()):.0f} us per expert, {len(served)} of {len(kp)} requests had misses")
            S.kpi["last_kpi_step"] = int(kp[:, 0].max())
        ps = S.tier.pool_stats(reset=True)
        cyc = [ps["cyc_prepare"], ps["cyc_fc1"], ps["cyc_act"], ps["cyc_fc2"]]
        if sum(cyc) > 0:
            tc = sum(cyc)
            detail += (f"; worker-0 cycles: prepare {100 * cyc[0] / tc:.0f} % fc1 {100 * cyc[1] / tc:.0f} % act "
                       f"{100 * cyc[2] / tc:.0f} % fc2 {100 * cyc[3] / tc:.0f} %, fc2 general path {ps['fc2_general']} of "
                       f"{ps['fc2_blocks']} blocks")
        if S.store is not None and S.store.tail:
            ts = S.tier.tail_stats(reset=True)
            detail += (f"; store tail: NVMe fetches {ts['fetches']} ({ts['fetch_ns'] / max(1, ts['fetches']) / 1e3:.0f} us per "
                       f"request), sync fetches {ts['sync_fetches']}, prefill cold records {ts['prefill_fetches']}, evictions "
                       f"{ts['evictions']}, io errors {ts['io_errors']}")
    except Exception as ex:   # diagnostics only
        detail = f"; kpi detail failed: {ex!r}"
    _log(f"step {S.step}: tier steps {tot['steps']} pairs {tot['pairs']} errors {tot['errors']}; cpu busy "
         f"{d_busy / 1e6 / d_steps:.2f} ms per tier step; pair hit rate {hit:.3f} (all {S.kpi['pairs_all']}, cpu "
         f"{S.kpi['pairs_cpu']}); promotions {S.kpi['promotions']} ({S.manager.stats}); "
         f"{LOG_EVERY / max(1e-6, now - S.kpi['last_log_t']):.1f} steps/s; host hook {S.kpi.get('hook_s', 0.0) * 1e3 / LOG_EVERY:.2f} "
         f"ms per step{detail}{_debug_compact_summary()}")
    S.kpi["busy_ns"], S.kpi["tier_steps"], S.kpi["last_log_t"], S.kpi["hook_s"] = tot["busy_ns"], tot["steps"], now, 0.0


_LAYOUT_NP: dict = {}


def _debug_check_promotions() -> None:
    """After promotions: the touched slots' bytes against a host-side gather of the records through the same
    permutation tables (FP4 -0 codes as +0: the repack kernel clears them, as vLLM does before b12x prepares a
    resident expert), and the slot tables against the host mirrors."""
    import k31_mxfp4 as K

    S.manager.copy.synchronize()
    torch.cuda.synchronize()
    if not _LAYOUT_NP:
        for name in NAMES:
            _LAYOUT_NP[name] = np.load(os.path.join(TABLES, f"b12x_layout_{name}.npy"))
    bad = checked = 0
    for li, experts in S.manager.last_promoted.items():
        P = S.pools[li]
        for e in experts:
            s = P.mapped(e)
            if s < 0:
                continue
            p = K.split_record(_record_host(li, e), S.tp)
            n13 = np.concatenate([p["w1n"].reshape(-1), p["w3n"].reshape(-1)])
            nib13 = np.stack((n13 & 0xF, n13 >> 4), axis=-1).reshape(-1)
            n2 = p["w2n"].reshape(-1)
            nib2 = np.stack((n2 & 0xF, n2 >> 4), axis=-1).reshape(-1)
            nib13[nib13 == 8] = 0
            nib2[nib2 == 8] = 0
            g13, g2 = nib13[_LAYOUT_NP["w13"]], nib2[_LAYOUT_NP["w2"]]
            exp = {"w13": (g13[0::2] | (g13[1::2] << 4)).astype(np.uint8), "w2": (g2[0::2] | (g2[1::2] << 4)).astype(np.uint8),
                   "w13s": np.concatenate([p["w1s"].reshape(-1), p["w3s"].reshape(-1)])[_LAYOUT_NP["w13s"]],
                   "w2s": p["w2s"].reshape(-1)[_LAYOUT_NP["w2s"]]}
            for name in NAMES:
                got = P.pool[name][s].contiguous().view(torch.uint8).cpu().numpy()
                checked += 1
                d = int((got != exp[name]).sum())
                if d:
                    bad += 1
                    _log(f"DEBUG layer {li} expert {e} slot {s} {name}: {d} of {got.size} bytes differ from the host gather")
        tab = P.slot_table.cpu().numpy()
        if not np.array_equal(tab, P.slot_of_expert):
            bad += 1
            _log(f"DEBUG layer {li}: the device slot table differs from the mirror in {int((tab != P.slot_of_expert).sum())} entries")
    _log(f"DEBUG step {S.step}: promotion check {checked} blocks, {bad} bad")
