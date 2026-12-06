"""JIT loader + host side of b12x_moe_prefill_fast_sm120.cu: the prefill MoE of b12x's `integration.tp_moe.dynamic`
deterministic path (FC1 + SwiGLU + MXFP8 quant, FC2, top-k sum) as pipelined CUDA kernels, bit for bit with spec B
(../b12x_moe_prefill_spec) and with b12x.

    from b12x_moe_prefill_fast_sm120 import moe_prefill_fast
    out, route, a_values, a_scales, inter, inter_sf, row_pair, counts = moe_prefill_fast(hidden, ids, weights, planes)

`planes` as in the spec loader: dict(w13=prepared.w13_rp, w13_sf=prepared.w13_sfb, w2=prepared.w2_rp, w2_sf=prepared.w2_sfb,
alpha=[E], input_global_scale=[E]|[1], down_alpha=[E], global_scale=[E]|[1]). `route_out` (optional, [>= T*topk, K] bf16):
the route rows go there (b12x's workspace.route_output when integrated); `topk_sum=False` skips the sum (b12x's own
TopKSum runs on the route rows instead). The routing (pair counts, padded expert offsets, the stable scatter, the CTA
work lists) is done on the GPU by the front-end kernel: no host synchronization. Tuning knobs (env, default = measured
best): VLLM_MOET_B12X_MOE_PREFILL_FAST_CFG1 / _CFG2 (stages, CTAs per SM: 0 = (3, 2), 1 = (4, 2)), _DYNAMIC (1 = atomic
work counter, 0 = static round-robin), _GRID1 / _GRID2 (CTA caps, 0 = occupancy). Every configuration computes the same bits.
The block-scaled QMMA needs sm_120a; the extension compiles on first import (~60 s) without fast-math / ftz.

Pre-quantized rows (the sequence-parallel MXFP8 all-gather of the MoE input, ../sp_moe_gather): `moe_prefill_fast(None, ids,
weights, planes, ..., a_values=q, a_scales=s)` with q uint8 [T, K] (e4m3, row-major) and s uint8 [T, K/32] (ue8m0, row-major)
skips the front-end's rows quant stage and feeds FC1 the given rows (the same bytes quant_row writes when they come from
FlashInfer's mxfp8 quantizer, see sp_moe_gather/test_prefill_sp_gather_tp4.py). `prequant_rows_supported()` tells whether the
built extension has that entry; without it the caller must pass bf16 rows. VLLM_MOET_B12X_MOE_PREFILL_FAST_NAME overrides the
extension's build name (a kernel variant next to the image's prebuilt one).

v9 (K-4): the producer-warp kernels (one warp issues the TMA / cp.async copies, 8 consumer warps never stop for a barrier or
address work; bit-identical to v8 by the harness) are selected per kernel by VLLM_MOET_B12X_MOE_PREFILL_FAST_WS1 (fc1) /
_WS2 (fc2): 0 = v8 (default), a mode = the ring (stages, CTAs per SM) - see the .cu; measured best fc1 2 (6 stages, 1 CTA/SM,
-4 % at 4096 rows), fc2 3 (4 stages, 2 CTAs/SM, -16 %); fc1 below _WS1_MIN_ROWS (256) rows stays on v8 (the 128-row replay
layers are at the DRAM floor).

v10 (K-5): fc1 as three warpgroups (`fc1_kernel_wg`: 8 consumer warps + 4 producer warps, one LDS.128 per A fragment from a layout
8-B cp.asyncs fill; at 2 CTAs/SM `setmaxnreg` 32 / 104) = WS1 modes 8 (3 stages, 2 CTAs/SM), 9 (4, 1), 10 (6, 1), 11 (7, 1); measured
best mode 9: fc1 -10.6 % at 4096 rows in the harness (913 vs 1 021 us), bit-identical; in situ (pipelined r26 step, WS1=9 WS2=3)
the 4096-row fc1 launches are -10.5 % (887 -> 794 us) but the 163K / 19K walls move <= 0.3 %.

MK-2 (megakernel stage 1, milestone 1): `VLLM_MOET_B12X_MOE_PREFILL_FAST_WS` >= 20 runs fc1 + SwiGLU/quant + fc2 as ONE persistent launch
(`moe_persistent_kernel`: v10's CTA, 1 CTA/SM x 12 warps, one work list with the fc2 items gated by per-expert fc1_done counters, every wait
watchdog-bounded - an expired wait records to pinned host memory and traps; the separate topk_sum_kernel follows). 20-25 = fc2 items of one
128-column tile with 4 / 6 / 7 / 3 / 5 / 2 ring stages, 30-35 = fc2 items of two tiles (the fc1-shaped stage; the faster form). Knobs:
_WS_LEAD (the work list's lead in experts, default 64; >= the expert count = every fc1 item before the first fc2 item), _WS_MIN_ROWS (default 0),
_WS_WATCHDOG_MS (2000), _WS_STATS=1 (per-item %globaltimer statistics, moe_prefill_ws_stats(); it selects the kernel's statistics form, whose
consumer K-loops ptxas schedules worse - a bench switch, never beside a timing), _WS_ROUTE_CS (streaming route-row stores, 1).
Bit-identical to v8/v9/v10 on W's harness (6/6 at 4096 and 128 rows, 3 runs); measured +2.6 % vs WS1=9 + WS2=3 at call1 4096 rows
(MK/REPORT.md 2) - off by default. The persistent launch needs contiguous rows and at least _WS_MIN_ROWS of them; a call without them runs
the separate kernels. In a process with _WS = 20 ... 35 no call runs the sum items below (`sum_items_mode()` is 0, the route rows are
written by every call and the separate topk_sum_kernel follows), whatever _SUM_ITEMS says.

`VLLM_MOET_B12X_MOE_PREFILL_FAST_WS=40` is the launch of mode 30 with the top-k sum as its work items (`moe_persistent_sum_kernel`, four
ring stages; no separate topk_sum_kernel): every FC1 item first, then per pair of 128-column tiles the FC2 items of every expert and,
_WS_SUM_LAG pairs later (default 1), the pair's sum items - the sum items of the FC2 kernel below, unchanged, which wait for the pair's
FC2 items with their watchdog-bounded poll and sum the pair's route rows while these are in L2 (_SUM_TOKENS, _SUM_DISCARD,
_SUM_ROUTE_HINT as below). A process in this mode answers `sum_items_mode()` 1; a call of it below _SUM_MIN_ROWS rows or without a
top-k sum runs mode 30's launch and the separate topk_sum_kernel, a call that cannot be persistent runs the separate kernels as a
process without _WS does. Because a pair's sum items wait for ALL its FC2 items, this launch - like the separate FC2 kernel with its
sum items, and unlike modes 20 ... 35 - stands for as long as a kernel of another stream holds one of the grid's SMs
(`test_persistent_watchdog_sm120.py --ws 40`). Off by default, not served.

K-12 (the route rows' DRAM round trip): `VLLM_MOET_B12X_MOE_PREFILL_FAST_SUM_ITEMS=1` (with WS2 >= 1) puts the FC2 work list in column-tile-major
order and runs the top-k sum as work items of `fc2_kernel_ws` (the sum items of a tile follow the FC2 items of tile + _SUM_LAG (2) and wait for
the tile's FC2 items with watchdog-bounded acquire polls; _SUM_TOKENS (256) tokens per item) so that a tile's route rows (6.3 MB at 4096 rows)
are summed while still in L2; `_SUM_DISCARD=1` drops the summed route lines from L2 without a write-back (the route buffer is scratch then:
`route_rows_consumed()`); `_W2_EVICT_FIRST=1` streams W2 with an L2 evict_first hint. The sum is topk_sum_kernel's chain in slot order (level
B); the separate topk_sum_kernel is skipped.

The m-tile loops: `VLLM_MOET_B12X_MOE_PREFILL_FAST_MT_LOOPS=1` (default 0) launches the served FC1 / FC2 modes (WS1 = 9, WS2 = 3) with the
consumers' stage loop specialised on the item's m-tiles. The served consumers run the QMMAs of an m-tile under a warp-uniform predicate,
and a QMMA under a false predicate keeps its stall and its place in the tensor pipe's issue throttle (eight warps per SM issue 614 M
QMMA slots per second when every slot executes and 658 M when none does), so an item pays for four m-tiles whatever it has: at 4096 rows
of a real prefill a row chunk has 2.9 of 4 m-tiles on average, and on FC1's 64-column tile every warp serves two of the four. With the
switch an item branches once (warp-uniform) to a loop that holds only its own m-tiles' loads and QMMAs - the same QMMAs on the same
operands in the same order per accumulator, bit-identical on W's harness. One RTX PRO 6000 Workstation card at 2.61 GHz, 4096 rows,
319 experts with the weights streamed: FC1 736 -> 666 us, FC2 464 -> 449 us, the call's kernels 1 241 -> 1 155 us (-6.9 %); six experts
with the weights in L2: 817 -> 780 us. FC2's specialised kernel is built for two CTAs per SM and takes 92 registers per thread (the
occupancy guard watches it as `fc2_kernel_ws_mt<4, 2>`). `mt_loops_supported()` tells whether the built extension has the kernels.

The first claim: `VLLM_MOET_B12X_MOE_PREFILL_FAST_FIRST_CLAIM=1` (default 0) launches the served FC1 / FC2 modes (WS1 = 9, WS2 = 3; with or
without the m-tile loops) with kernels whose CTAs claim their FIRST work item from the work counter, as every later item. In the served
kernels a CTA's first item is the one of its block index: FC1 cannot end, and FC2's sum items of the first column tile cannot pass,
before the last CTA of the grid has run that item - so a kernel of another stream that holds one of the grid's SMs when FC1 or FC2
starts (a collective needs whole SMs) holds the call for as long as it stays, and past the watchdog the launch traps. With the switch a
CTA that has not been dispatched owns nothing; the CTAs that run take every item. Which CTA computes an item changes, as it already does
for every item but the first; the items and their arithmetic do not: bit-identical alternatives. `first_claim_supported()` tells whether
the built extension has the kernels; `watchdog_record()` returns the record of an expired wait.

The FC1 epilogue with its values defined on every path: `VLLM_MOET_B12X_MOE_PREFILL_FAST_FC1_FZ=1` (default 0) launches the served FC1
mode (WS1 = 9; with or without the m-tile loops and the first claim) with the kernel's `FZ` form. The epilogue packs an item's
activated values into 32 floats per thread, written for an active m-tile before the consumers' barrier and read behind it under the
same condition - which the compiler cannot join, so on the other path the values are undefined, stay live around the whole item loop
and hold 32 registers of every consumer thread through the stage loops. The `FZ` form zero-fills them at the head of the epilogue; the
zeros are never read: the same bits, fewer registers per thread. FC2, the other FC1 modes and the calls below `_WS1_MIN_ROWS` rows
(FC1 v8) are not affected. `fc1_fz_supported()` tells whether the built extension has the kernels.

The twins of the served FC1 / FC2 kernels: `VLLM_MOET_B12X_MOE_PREFILL_FAST_FC_TEXT=1|2` (default 0). Four kernels - the served modes'
(WS1 = 9, WS2 = 3) without and with the m-tile loops - are instantiated twice more in the extension (template parameter `TX`), which
the compiler turns into the same text as the kernel itself. A build step (`splice_fc_texts.py`) may write a pinned text of a kernel
- another assembler's schedule of the same instructions, `fc_texts/` with its manifest - over that kernel's `TX = 1` twin. `1`
launches the twins that carry a pinned text, `2` the twins with the compiler's own text (the same text at a twin's place: what a
pair needs as its other state), `0` the kernels as before. The key acts only on the kernels whose pinned text this process found in
its loaded extension (checked once, digest and bytes; `fc_text_mask()`), and only on a call that launches exactly such a kernel -
not with the first claim, not with `FZ`; every other call launches what it launches without the key. The same instructions on the
same data: bit-identical alternatives. `fc_text_supported()` tells whether the built extension has the twins.
"""
from __future__ import annotations

import functools
import os
from pathlib import Path

import torch

_HERE = Path(__file__).resolve().parent
N_INTERMEDIATE = 576


@functools.lru_cache(maxsize=None)
def _ext():
    from torch.utils.cpp_extension import load

    os.environ["TORCH_CUDA_ARCH_LIST"] = os.environ.get("VLLM_MOET_B12X_MOE_PREFILL_FAST_ARCH", "12.0a")
    return load(
        name=os.environ.get("VLLM_MOET_B12X_MOE_PREFILL_FAST_NAME", "vllm_moet_b12x_moe_prefill_fast_sm120"),
        sources=[str(_HERE / "b12x_moe_prefill_fast_sm120.cu")],
        # MK-4 / L3: extra nvcc flags, space- or comma-separated (a docker -e value cannot carry spaces), default L3 FC1/FC2 opt
        extra_cuda_cflags=["-O3", "-std=c++20"] + os.environ.get("VLLM_MOET_B12X_MOE_PREFILL_FAST_NVCC_EXTRA", "-DVLLM_MOET_L3_FC12_OPT=1").replace(",", " ").split(),
        extra_cflags=["-O3", "-std=c++20"],
        verbose=False,
    )


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


def prequant_rows_supported() -> bool:
    """Whether the built extension takes pre-quantized rows (a_values / a_scales) in place of the bf16 rows."""
    return hasattr(_ext(), "prequant_rows_supported")


def strided_rows_supported() -> bool:
    """Whether the built extension takes a_values / a_scales as row-strided views (unit column stride, row strides and bases a
    multiple of 4 bytes) - e.g. buf[:, :K] and buf[:, K:K + K // 32] of one gathered [T, K + K // 32 + ...] buffer (session
    U's one-all-gather follow-up); older builds get contiguous copies."""
    return hasattr(_ext(), "strided_rows_supported")


def sum_items_mode() -> int:
    """K-12: the fc2 sum-items mode this process runs with (VLLM_MOET_B12X_MOE_PREFILL_FAST_SUM_ITEMS with WS2 >= 1; 0 = off / older build)."""
    e = _ext()
    return int(e.sum_items_mode()) if hasattr(e, "sum_items_mode") else 0


def route_rows_consumed() -> bool:
    """K-12: whether the route rows are summed and dropped from L2 inside fc2 (SUM_ITEMS=1 + SUM_DISCARD=1): the returned `route` tensor is
    scratch then (unspecified content); the top-k sum `out` is the interface."""
    e = _ext()
    return bool(e.route_rows_consumed()) if hasattr(e, "route_rows_consumed") else False


def sum_skip_neg_supported() -> bool:
    """Whether the built extension supports opt-in id < 0 read-skip in fc2_sum_item (VLLM_MOET_B12X_MOE_PREFILL_FAST_SUM_SKIP_NEG=0|1|auto)."""
    return hasattr(_ext(), "set_sum_skip_neg")


def sum_skip_neg_auto_supported() -> bool:
    """Whether the built extension supports dynamic per-call skip_neg=auto (n_valid < T_padded)."""
    return hasattr(_ext(), "moe_prefill_fast_skip_neg_counters")


def _parse_skip_neg_mode(mode: int | str) -> int:
    if isinstance(mode, str):
        s = mode.strip().lower()
        if s in ("auto", "2"):
            return 2
        if s in ("1", "on", "true"):
            return 1
        if s in ("0", "off", "false", ""):
            return 0
        if s == "-1":
            return -1
        raise ValueError(f"invalid skip_neg mode: {mode!r} (expected 0/off, 1/on, 2/auto, or -1)")
    return int(mode)


def sum_skip_neg_mode() -> int:
    """Effective fc2_sum_item id < 0 read-skip mode (0=off, 1=on, 2=auto)."""
    e = _ext()
    return int(e.get_sum_skip_neg()) if hasattr(e, "get_sum_skip_neg") else 0


def set_sum_skip_neg(mode: int | str) -> None:
    """Runtime override for fc2_sum_item id < 0 read-skip (-1 = env default, 0/off, 1/on, 2/auto)."""
    e = _ext()
    if hasattr(e, "set_sum_skip_neg"):
        e.set_sum_skip_neg(_parse_skip_neg_mode(mode))


_FC_MOD = None


def _infer_n_valid(t_padded: int) -> int:
    """Zero-sync host lookup of num_actual_tokens from active vLLM ForwardContext (-1 if unavailable)."""
    global _FC_MOD
    if _FC_MOD is None:
        try:
            import vllm.forward_context as _fc

            _FC_MOD = _fc
        except Exception:  # noqa: BLE001
            _FC_MOD = False
    if not _FC_MOD:
        return -1
    try:
        if not _FC_MOD.is_forward_context_available():
            return -1
        fc = _FC_MOD.get_forward_context()
        am = getattr(fc, "attn_metadata", None)
        if isinstance(am, dict):
            for m in am.values():
                nat = getattr(m, "num_actual_tokens", None)
                if isinstance(nat, int) and 0 <= nat <= t_padded:
                    return nat
        elif isinstance(am, list):
            for d in am:
                if isinstance(d, dict):
                    for m in d.values():
                        nat = getattr(m, "num_actual_tokens", None)
                        if isinstance(nat, int) and 0 <= nat <= t_padded:
                            return nat
        elif am is not None:
            nat = getattr(am, "num_actual_tokens", None)
            if isinstance(nat, int) and 0 <= nat <= t_padded:
                return nat
    except Exception:  # noqa: BLE001
        return -1
    return -1


# ----------------------------------------------------------------------------------------------------------------------------------
# The runtime A/B switch and the activation counters of this module (both off by default):
#   VLLM_MOET_RUNTIME_AB=1          the runtime A/B switch for this module's level-B paths: a flat JSON object switch -> value in the
#                                   control file VLLM_MOET_RUNTIME_AB_FILE (default /dev/shm/vllm_moet_ab.json; the serving container's
#                                   /dev/shm is shared by its API server, engine and workers, so `docker exec <c> sh -c 'echo ... > ...'`
#                                   reaches every rank). Keys of this module: B12X_MOE_PREFILL_FAST_SUM_ITEMS (0 / 1 - the sum items with
#                                   their _DISCARD / _ROUTE_HINT companions as one unit), B12X_MOE_PREFILL_FAST_WS1 (0..11; 0 = v8,
#                                   9 = v10), B12X_MOE_PREFILL_FAST_MT_LOOPS (0 / 1 - the m-tile loops of the served FC1 / FC2
#                                   modes), B12X_MOE_PREFILL_FAST_FIRST_CLAIM (0 / 1 - the first-claim kernels of the same modes),
#                                   B12X_MOE_PREFILL_FAST_FC1_FZ (0 / 1 - the served FC1 mode's kernel with its epilogue values defined
#                                   on every path) and B12X_MOE_PREFILL_FAST_FC_TEXT (0 / 1 / 2 - the twins of the served FC1 / FC2
#                                   kernels: 1 = the twins with a pinned text, 2 = the twins with the compiler's text); in
#                                   the log lines the newer keys carry their full names, the two older keys their short tokens
#                                   SUM_ITEMS / WS1. Every rank stats the file at most once per 100 ms (at the entry of moe_prefill_fast, i.e.
#                                   at a MoE-call boundary - this module has no view of the prefill forward; the states are bit-identical
#                                   alternatives, so a flip between two calls of one step changes no bits), re-reads it only when mtime or
#                                   size changed, applies the values through the extension's set_runtime_switches, logs one line per rank
#                                   per change ("runtime A/B: SUM_ITEMS 1 -> 0"). A missing / unreadable / malformed file, a key of this
#                                   module it does not know, or a value out of range = keep the current state (one WARNING, once per
#                                   cause). Keys outside this module's namespace are other modules' business (ignored silently). Default
#                                   0 = today's behaviour exactly (no stat call, no import of json).
#   VLLM_MOET_B12X_MOE_PREFILL_FAST_STATS_EVERY=N   task B: every N calls one line per rank with the activation counters of the switched
#                                   paths (calls / rows through fc1 v10 vs v8/v9, fc2 with the sum items vs fc2 + topk_sum_kernel,
#                                   fc1 / fc2 with the m-tile loops) -
#                                   default 0 = only on demand: `touch /dev/shm/vllm_moet_stats` (VLLM_MOET_RUNTIME_STATS_FILE) -> one
#                                   line per rank at the next call boundary (checked every 64 calls: one os.stat per 64 calls; the file's
#                                   mtime is remembered, so one touch = one line per rank). Cost when not requested: one integer add per
#                                   counter per call in the extension + the 1/64 stat.
_RT_STATE: dict = {"on": None, "next_poll": 0.0, "sig": None, "warned": set(), "calls": 0, "stats_mtime": None, "stats_every": None}


# The grid caps as runtime keys: a control-file value overrides the environment's VLLM_MOET_B12X_MOE_PREFILL_FAST_GRID1 / _GRID2
# (-1 = no override). The caps were always arguments of the extension's entry, taken per call; every grid computes the same bits.
_RT_GRID = {"GRID1": -1, "GRID2": -1}


def _grid_eff(name: str) -> int:
    v = _RT_GRID[name]
    return v if v >= 0 else _env_int("VLLM_MOET_B12X_MOE_PREFILL_FAST_" + name, 0)


def grid_caps() -> dict:
    """The effective CTA caps of FC1 / FC2 of this process (0 = no cap = the occupancy grid): the runtime key's value, else the
    environment's. A cap of the SM count or more is spread over all SMs (the SMs beyond `cap - SMs` carry one CTA instead of the
    kernel's CTAs per SM); a cap below the SM count leaves SMs without a CTA of the kernel."""
    return {"GRID1": _grid_eff("GRID1"), "GRID2": _grid_eff("GRID2")}


def _rt_log(msg: str) -> None:
    import sys

    try:
        dev = torch.cuda.current_device()
    except Exception:  # noqa: BLE001
        dev = "?"
    print(f"[vllm-moet fast prefill MoE, device {dev}] {msg}", file=sys.stderr, flush=True)


def _rt_warn_once(key: str, msg: str) -> None:
    if key not in _RT_STATE["warned"]:
        _RT_STATE["warned"].add(key)
        _rt_log("WARNING: " + msg)


def occupancy_facts() -> list:
    """What every WS launch family got at its first launch in this process: (kernel, stages, min blocks, registers per thread, CTAs per SM
    from the occupancy query, CTAs per SM its mode was measured with or 0 when that is not on record, SMs). Empty with an older build."""
    e = _ext()
    return [tuple(f) for f in e.occupancy_facts()] if hasattr(e, "occupancy_facts") else []


_OCC_SEEN = [0]


def _occ_guard() -> None:
    """One WARNING per kernel that launches with fewer CTAs per SM than its mode was measured with: the grid is sms x the occupancy the
    build's register count leaves, so a kernel that gained a register (a source change, another ptxas after an image rebuild) can lose
    half its grid without any error - FC2's v9 kernel sits exactly on that count (96 registers per thread for two CTAs per SM)."""
    facts = occupancy_facts()
    for kernel, s, mb, regs, occ, expect, sms in facts[_OCC_SEEN[0]:]:
        if expect > 0 and occ < expect:
            _rt_log(f"WARNING: {kernel}<{s}, {mb}> launches with {occ} CTA(s) per SM (grid {sms * max(occ, 1)}) where its mode was measured with "
                    f"{expect} (grid {sms * expect}): {regs} registers per thread in this build leave no room for more - the kernel is slower than "
                    "measured (FC2: 10-15 %). Check the build (a source change or another ptxas); "
                    "VLLM_MOET_B12X_MOE_PREFILL_FAST_OCC_STRICT=1 refuses such a launch")
    _OCC_SEEN[0] = len(facts)


def mt_loops_supported() -> bool:
    """Whether the built extension has the m-tile loops (VLLM_MOET_B12X_MOE_PREFILL_FAST_MT_LOOPS and its runtime key)."""
    return hasattr(_ext(), "set_mt_loops")


def first_claim_supported() -> bool:
    """Whether the built extension has the first-claim kernels (VLLM_MOET_B12X_MOE_PREFILL_FAST_FIRST_CLAIM and its runtime key)."""
    return hasattr(_ext(), "set_first_claim")


def fc1_fz_supported() -> bool:
    """Whether the built extension has the FZ form of the served FC1 kernels (VLLM_MOET_B12X_MOE_PREFILL_FAST_FC1_FZ and its runtime
    key): the FC1 epilogue with its values defined on every path."""
    return hasattr(_ext(), "set_fc1_fz")


def fc_text_supported() -> bool:
    """Whether the built extension has the twins of the served FC1 / FC2 kernels (VLLM_MOET_B12X_MOE_PREFILL_FAST_FC_TEXT and its
    runtime key)."""
    return hasattr(_ext(), "set_fc_text")


_FC_TEXT = {"mask": None}


def fc_text_mask() -> int:
    """The kernels whose pinned text stands in this process's loaded extension (bit 0 fc1, bit 1 fc2, bit 2 fc1 with the m-tile
    loops, bit 3 fc2 with them), found once per process and handed to the extension: for every text of fc_texts/fc_texts.json the
    file's digest must be the manifest's and its bytes must lie in the extension's file exactly once. Anything else - no manifest,
    another digest, a build without the splice - leaves the kernel's bit clear with one WARNING, and the key then launches nothing
    new for that kernel. 0 with a build that has no twins."""
    if _FC_TEXT["mask"] is not None:
        return _FC_TEXT["mask"]
    _FC_TEXT["mask"] = mask = 0
    if not fc_text_supported():
        return 0
    import hashlib
    import json

    e = _ext()
    found = []
    try:
        man = json.loads((_HERE / "fc_texts" / "fc_texts.json").read_text(encoding="utf-8"))
        blob = Path(e.__file__).read_bytes()
        for t in man["texts"]:
            k = man["kernels"][t["kernel"]]
            body = (_HERE / "fc_texts" / t["file"]).read_bytes()
            if hashlib.sha256(body).hexdigest() != t["sha256"] or len(body) != int(k["text_bytes"]):
                _rt_warn_once("fctext:" + t["name"], f"fc texts: {t['file']} is not the manifest's text of {t['kernel']} - its twin is not used")
            elif blob.count(body) != 1:
                _rt_warn_once("fctext:" + t["name"], f"fc texts: {t['name']} does not stand in the loaded extension {e.__file__} "
                              f"(found {blob.count(body)} times; a build without the splice step?) - its twin is not used")
            else:
                mask |= 1 << int(k["bit"])
                found.append(f"{t['name']} for {t['kernel']} (sha256 {t['sha256'][:16]})")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        mask = 0
        _rt_warn_once("fctext", f"fc texts: no usable manifest beside the module ({exc!r}) - no twin is used")
    e.set_fc_text_mask(int(mask))
    _FC_TEXT["mask"] = mask
    _rt_log(f"fc texts: mask {mask} - " + ("; ".join(found) if found else "no pinned text in the loaded extension"))
    return mask


def watchdog_record(clear: bool = False) -> list[int]:
    """The record of an expired bounded wait of this process: [set, what, item, need, seen, smid, block, watchdog_ms] (pinned host
    memory: readable after the trapped launch, without a CUDA call). what 100 + n = a sum item of FC2 waited for the FC2 items of
    column tile n (`need - seen` arrivals missing, 8 per FC2 item; in the persistent launch with the sum inside: the FC2 items of
    the tile's pair); 1 / 2 and 10 + site = the waits of the persistent launch. The
    kernel stores `set` last, right before it traps, and that store does not always reach the host: a filled record counts as set
    here whatever the build of the extension says. All zero = no expired wait (since the last `clear`)."""
    e = _ext()
    if not hasattr(e, "moe_prefill_ws_error"):
        return [0] * 8
    r = [int(v) for v in e.moe_prefill_ws_error(bool(clear))]
    if r[0] == 0 and (r[1] != 0 or r[7] != 0):
        r[0] = 1
    return r


def runtime_switches() -> dict:
    """The effective switch values of this process (env or runtime override): ws1, sum_items, sum_discard, sum_route_hint and, with a
    build that has them, mt_loops, first_claim, fc1_fz, fc_text, l2_persist and w1_evict_first."""
    e = _ext()
    if not hasattr(e, "get_runtime_switches"):
        return {}
    ws1, si, sd, sh = (int(v) for v in e.get_runtime_switches())
    sw = {"WS1": ws1, "SUM_ITEMS": si, "SUM_DISCARD": sd, "SUM_ROUTE_HINT": sh}
    if hasattr(e, "get_mt_loops"):
        sw["MT_LOOPS"] = int(e.get_mt_loops())
    if hasattr(e, "get_first_claim"):
        sw["FIRST_CLAIM"] = int(e.get_first_claim())
    if hasattr(e, "get_fc1_fz"):
        sw["FC1_FZ"] = int(e.get_fc1_fz())
    if hasattr(e, "get_fc_text"):
        sw["FC_TEXT"] = int(e.get_fc_text())
    if hasattr(e, "get_l2_switches"):
        l2p, w1ef = (int(v) for v in e.get_l2_switches())
        sw["L2_PERSIST"] = l2p
        sw["W1_EVICT_FIRST"] = w1ef
    if hasattr(e, "get_sum_skip_neg"):
        sw["SUM_SKIP_NEG"] = int(e.get_sum_skip_neg())
    if hasattr(e, "get_fc1_m16"):
        sw["FC1_M16"] = int(e.get_fc1_m16())
    return sw


def apply_runtime_switches(values: dict) -> list[str]:
    """Apply {"B12X_MOE_PREFILL_FAST_SUM_ITEMS": 0|1, "B12X_MOE_PREFILL_FAST_WS1": 0..11, "B12X_MOE_PREFILL_FAST_MT_LOOPS": 0|1,
    "B12X_MOE_PREFILL_FAST_FIRST_CLAIM": 0|1, "B12X_MOE_PREFILL_FAST_FC1_FZ": 0|1, "B12X_MOE_PREFILL_FAST_FC_TEXT": 0|1|2,
    "B12X_MOE_PREFILL_FAST_L2_PERSIST": 0..3, "B12X_MOE_PREFILL_FAST_W1_EVICT_FIRST": 0|1,
    "B12X_MOE_PREFILL_FAST_GRID1": 0..4096, "B12X_MOE_PREFILL_FAST_GRID2": 0..4096}
    (keys of other modules ignored); returns the change descriptions. A key the file does not carry goes back to its env value (-1); an
    out-of-range value keeps the current effective value (one WARNING). The sum-items unit sets SUM_ITEMS, SUM_DISCARD and
    SUM_ROUTE_HINT together."""
    e = _ext()
    if not hasattr(e, "set_runtime_switches"):
        _rt_warn_once("ext", "this build of the extension has no set_runtime_switches entry: runtime A/B inactive")
        return []
    cur = runtime_switches()
    ws1_arg, si_arg, mt_arg, fc_arg, fz_arg, tx_arg, l2p_arg, w1ef_arg, sn_arg, m16_arg = -1, -1, -1, -1, -1, -1, -1, -1, -1, -1
    grid_arg = {"GRID1": -1, "GRID2": -1}
    grid_was = {k: _grid_eff(k) for k in grid_arg}
    has_mt = hasattr(e, "set_mt_loops")
    has_fc = hasattr(e, "set_first_claim")
    has_fz = hasattr(e, "set_fc1_fz")
    has_tx = hasattr(e, "set_fc_text")
    has_l2 = hasattr(e, "set_l2_switches")
    has_sn = hasattr(e, "set_sum_skip_neg")
    has_m16 = hasattr(e, "set_fc1_m16")
    for key, val in values.items():
        if not isinstance(key, str) or not key.startswith("B12X_MOE_PREFILL_FAST_"):
            continue
        if key == "B12X_MOE_PREFILL_FAST_SUM_SKIP_NEG" and has_sn:
            try:
                sv = _parse_skip_neg_mode(val)
            except (TypeError, ValueError):
                sv = -2
            if sv in (0, 1, 2):
                sn_arg = sv
            else:
                sn_arg = cur["SUM_SKIP_NEG"]
                _rt_warn_once("val:" + key, f"runtime A/B: {key}={val!r} out of range (0 / 1 / 2 / auto) - kept {cur['SUM_SKIP_NEG']}")
            continue
        try:
            v = int(val)
        except (TypeError, ValueError):
            v = -2
        if key == "B12X_MOE_PREFILL_FAST_SUM_ITEMS":
            if v in (0, 1):
                si_arg = v
            else:
                si_arg = cur["SUM_ITEMS"]
                _rt_warn_once("val:" + key, f"runtime A/B: {key}={val!r} out of range (0 / 1) - kept {cur['SUM_ITEMS']}")
        elif key == "B12X_MOE_PREFILL_FAST_WS1":
            if 0 <= v <= 11:
                ws1_arg = v
            else:
                ws1_arg = cur["WS1"]
                _rt_warn_once("val:" + key, f"runtime A/B: {key}={val!r} out of range (0..11) - kept {cur['WS1']}")
        elif key == "B12X_MOE_PREFILL_FAST_MT_LOOPS" and has_mt:
            if v in (0, 1):
                mt_arg = v
            else:
                mt_arg = cur["MT_LOOPS"]
                _rt_warn_once("val:" + key, f"runtime A/B: {key}={val!r} out of range (0 / 1) - kept {cur['MT_LOOPS']}")
        elif key == "B12X_MOE_PREFILL_FAST_FIRST_CLAIM" and has_fc:
            if v in (0, 1):
                fc_arg = v
            else:
                fc_arg = cur["FIRST_CLAIM"]
                _rt_warn_once("val:" + key, f"runtime A/B: {key}={val!r} out of range (0 / 1) - kept {cur['FIRST_CLAIM']}")
        elif key == "B12X_MOE_PREFILL_FAST_FC1_FZ" and has_fz:
            if v in (0, 1):
                fz_arg = v
            else:
                fz_arg = cur["FC1_FZ"]
                _rt_warn_once("val:" + key, f"runtime A/B: {key}={val!r} out of range (0 / 1) - kept {cur['FC1_FZ']}")
        elif key == "B12X_MOE_PREFILL_FAST_FC_TEXT" and has_tx:
            if v in (0, 1, 2):
                tx_arg = v
            else:
                tx_arg = cur["FC_TEXT"]
                _rt_warn_once("val:" + key, f"runtime A/B: {key}={val!r} out of range (0 / 1 / 2) - kept {cur['FC_TEXT']}")
        elif key == "B12X_MOE_PREFILL_FAST_L2_PERSIST" and has_l2:
            if 0 <= v <= 3:
                l2p_arg = v
            else:
                l2p_arg = cur["L2_PERSIST"]
                _rt_warn_once("val:" + key, f"runtime A/B: {key}={val!r} out of range (0..3) - kept {cur['L2_PERSIST']}")
        elif key == "B12X_MOE_PREFILL_FAST_W1_EVICT_FIRST" and has_l2:
            if v in (0, 1):
                w1ef_arg = v
            else:
                w1ef_arg = cur["W1_EVICT_FIRST"]
                _rt_warn_once("val:" + key, f"runtime A/B: {key}={val!r} out of range (0 / 1) - kept {cur['W1_EVICT_FIRST']}")
        elif key == "B12X_MOE_PREFILL_FAST_FC1_M16" and has_m16:
            if v in (0, 1, 2):
                m16_arg = v
            else:
                m16_arg = cur["FC1_M16"]
                _rt_warn_once("val:" + key, f"runtime A/B: {key}={val!r} out of range (0 / 1 / 2) - kept {cur['FC1_M16']}")
        elif key in ("B12X_MOE_PREFILL_FAST_GRID1", "B12X_MOE_PREFILL_FAST_GRID2"):
            name = key[-5:]
            if 0 <= v <= 4096:
                grid_arg[name] = v
            else:
                grid_arg[name] = grid_was[name]
                _rt_warn_once("val:" + key, f"runtime A/B: {key}={val!r} out of range (0..4096) - kept {grid_was[name]}")
        else:
            _rt_warn_once("key:" + key, f"runtime A/B: unknown key {key} of this module - ignored")
    sd_arg = sh_arg = si_arg  # the unit: discard + evict_last hint follow the sum items (-1 = env for all three)
    e.set_runtime_switches(int(ws1_arg), int(si_arg), int(sd_arg), int(sh_arg))
    if has_mt:
        e.set_mt_loops(int(mt_arg))
    if has_fc:
        e.set_first_claim(int(fc_arg))
    if has_fz:
        e.set_fc1_fz(int(fz_arg))
    if has_tx:
        e.set_fc_text(int(tx_arg))
    if has_l2:
        e.set_l2_switches(int(l2p_arg), int(w1ef_arg))
    if has_sn:
        e.set_sum_skip_neg(int(sn_arg))
    if has_m16:
        e.set_fc1_m16(int(m16_arg))
    now = runtime_switches()
    changes = []
    _RT_GRID.update(grid_arg)  # a key the file does not carry goes back to its environment value
    for name in ("GRID1", "GRID2"):
        if _grid_eff(name) != grid_was[name]:
            changes.append(f"B12X_MOE_PREFILL_FAST_{name} {grid_was[name]} -> {_grid_eff(name)}")
    if now["WS1"] != cur["WS1"]:
        changes.append(f"WS1 {cur['WS1']} -> {now['WS1']}")
    if has_mt and now["MT_LOOPS"] != cur["MT_LOOPS"]:
        changes.append(f"B12X_MOE_PREFILL_FAST_MT_LOOPS {cur['MT_LOOPS']} -> {now['MT_LOOPS']}")  # a newer key: its full name
    if has_fc and now["FIRST_CLAIM"] != cur["FIRST_CLAIM"]:
        changes.append(f"B12X_MOE_PREFILL_FAST_FIRST_CLAIM {cur['FIRST_CLAIM']} -> {now['FIRST_CLAIM']}")
    if has_fz and now["FC1_FZ"] != cur["FC1_FZ"]:
        changes.append(f"B12X_MOE_PREFILL_FAST_FC1_FZ {cur['FC1_FZ']} -> {now['FC1_FZ']}")
    if has_tx and now["FC_TEXT"] != cur["FC_TEXT"]:
        changes.append(f"B12X_MOE_PREFILL_FAST_FC_TEXT {cur['FC_TEXT']} -> {now['FC_TEXT']}")
    if has_l2 and now["L2_PERSIST"] != cur["L2_PERSIST"]:
        changes.append(f"B12X_MOE_PREFILL_FAST_L2_PERSIST {cur['L2_PERSIST']} -> {now['L2_PERSIST']}")
    if has_l2 and now["W1_EVICT_FIRST"] != cur["W1_EVICT_FIRST"]:
        changes.append(f"B12X_MOE_PREFILL_FAST_W1_EVICT_FIRST {cur['W1_EVICT_FIRST']} -> {now['W1_EVICT_FIRST']}")
    if has_sn and now["SUM_SKIP_NEG"] != cur["SUM_SKIP_NEG"]:
        changes.append(f"B12X_MOE_PREFILL_FAST_SUM_SKIP_NEG {cur['SUM_SKIP_NEG']} -> {now['SUM_SKIP_NEG']}")
    if has_m16 and now["FC1_M16"] != cur["FC1_M16"]:
        changes.append(f"B12X_MOE_PREFILL_FAST_FC1_M16 {cur['FC1_M16']} -> {now['FC1_M16']}")
    if (now["SUM_ITEMS"], now["SUM_DISCARD"], now["SUM_ROUTE_HINT"]) != (cur["SUM_ITEMS"], cur["SUM_DISCARD"], cur["SUM_ROUTE_HINT"]):
        changes.append(f"SUM_ITEMS {cur['SUM_ITEMS']} -> {now['SUM_ITEMS']} (DISCARD {cur['SUM_DISCARD']} -> {now['SUM_DISCARD']}, "
                       f"ROUTE_HINT {cur['SUM_ROUTE_HINT']} -> {now['SUM_ROUTE_HINT']})")
    for c in changes:
        _rt_log("runtime A/B: " + c)
    return changes


def _runtime_ab_poll() -> None:
    import time

    now = time.monotonic()
    if now < _RT_STATE["next_poll"]:
        return
    _RT_STATE["next_poll"] = now + 0.1
    path = os.environ.get("VLLM_MOET_RUNTIME_AB_FILE", "/dev/shm/vllm_moet_ab.json")
    try:
        st = os.stat(path)
    except OSError:
        _rt_warn_once("missing", f"runtime A/B: control file {path} missing or unreadable - the current state is kept until it appears")
        return
    sig = (st.st_mtime_ns, st.st_size)
    if sig == _RT_STATE["sig"]:
        return
    _RT_STATE["sig"] = sig
    import json

    try:
        with open(path, encoding="utf-8") as f:
            values = json.load(f)
        if not isinstance(values, dict):
            raise ValueError("not a JSON object")
    except (OSError, ValueError) as exc:
        _rt_warn_once("malformed", f"runtime A/B: control file {path} malformed ({exc}) - the current state is kept")
        return
    _RT_STATE["warned"].discard("missing")
    _RT_STATE["warned"].discard("malformed")
    apply_runtime_switches(values)


def activation_counters(clear: bool = False) -> dict:
    """Task B: the extension's activation counters of this process (calls / rows per switched path)."""
    e = _ext()
    if not hasattr(e, "moe_prefill_fast_counters"):
        return {}
    c = [int(v) for v in e.moe_prefill_fast_counters(bool(clear))]
    out = {"fc1_v10": (c[0], c[1]), "fc1_v8_v9": (c[2], c[3]), "fc2_sum_items": (c[4], c[5]), "fc2_topk_sum_kernel": (c[6], c[7])}
    if hasattr(e, "moe_prefill_fast_mt_counters"):
        t = [int(v) for v in e.moe_prefill_fast_mt_counters(bool(clear))]
        out["fc1_mt_loops"] = (t[0], t[1])
        out["fc2_mt_loops"] = (t[2], t[3])
    if hasattr(e, "moe_prefill_fast_fc_counters"):
        t = [int(v) for v in e.moe_prefill_fast_fc_counters(bool(clear))]
        out["fc1_first_claim"] = (t[0], t[1])
        out["fc2_first_claim"] = (t[2], t[3])
    if hasattr(e, "moe_prefill_fast_fz_counters"):
        t = [int(v) for v in e.moe_prefill_fast_fz_counters(bool(clear))]
        out["fc1_fz"] = (t[0], t[1])
    if hasattr(e, "moe_prefill_fast_tx_counters"):  # the twins: launches of the pinned texts, then of the twins with the compiler's text
        t = [int(v) for v in e.moe_prefill_fast_tx_counters(bool(clear))]
        out["fc1_text"], out["fc2_text"], out["fc1_twin"], out["fc2_twin"] = (t[0], t[1]), (t[2], t[3]), (t[4], t[5]), (t[6], t[7])
    if hasattr(e, "moe_prefill_fast_skip_neg_counters"):
        t = [int(v) for v in e.moe_prefill_fast_skip_neg_counters(bool(clear))]
        out["fc2_skip_neg"], out["fc2_skip_neg_auto_full"] = (t[0], t[1]), (t[2], t[3])
    if hasattr(e, "moe_prefill_fast_m16_counters"):
        t = [int(v) for v in e.moe_prefill_fast_m16_counters(bool(clear))]
        out["fc1_m16_cuda"], out["fc1_m16_sass"] = (t[0], t[1]), (t[2], t[3])
    return out


def _stats_line(reason: str) -> None:
    c = activation_counters()
    sw = runtime_switches()
    mt_cnt = mt_tok = ""
    if "MT_LOOPS" in sw and "fc1_mt_loops" in c:  # a build with the m-tile loops: their counters and their token join the line
        mt_cnt = f", fc1 m-tile loops {c['fc1_mt_loops'][0]} / {c['fc1_mt_loops'][1]}, fc2 m-tile loops {c['fc2_mt_loops'][0]} / {c['fc2_mt_loops'][1]}"
        mt_tok = f" B12X_MOE_PREFILL_FAST_MT_LOOPS={sw['MT_LOOPS']}"
    if "FIRST_CLAIM" in sw and "fc1_first_claim" in c:  # a build with the first-claim kernels: the same
        mt_cnt += f", fc1 first claim {c['fc1_first_claim'][0]} / {c['fc1_first_claim'][1]}, fc2 first claim {c['fc2_first_claim'][0]} / {c['fc2_first_claim'][1]}"
        mt_tok += f" B12X_MOE_PREFILL_FAST_FIRST_CLAIM={sw['FIRST_CLAIM']}"
    if "FC1_FZ" in sw and "fc1_fz" in c:  # a build with the FZ form of the served FC1 kernels: the same
        mt_cnt += f", fc1 fz {c['fc1_fz'][0]} / {c['fc1_fz'][1]}"
        mt_tok += f" B12X_MOE_PREFILL_FAST_FC1_FZ={sw['FC1_FZ']}"
    if "FC_TEXT" in sw and "fc1_text" in c:  # a build with the twins of the served FC1 / FC2 kernels: the same, and the loader's mask
        mt_cnt += (f", fc1 text {c['fc1_text'][0]} / {c['fc1_text'][1]}, fc2 text {c['fc2_text'][0]} / {c['fc2_text'][1]}"
                   f", fc1 twin {c['fc1_twin'][0]} / {c['fc1_twin'][1]}, fc2 twin {c['fc2_twin'][0]} / {c['fc2_twin'][1]}")
        mt_tok += f" B12X_MOE_PREFILL_FAST_FC_TEXT={sw['FC_TEXT']} FC_TEXT_MASK={_FC_TEXT['mask'] or 0}"  # the mask as found (0: not looked for)
    if "SUM_SKIP_NEG" in sw and "fc2_skip_neg" in c:
        mt_cnt += (f", fc2 skip_neg {c['fc2_skip_neg'][0]} / {c['fc2_skip_neg'][1]}"
                   f", fc2 skip_neg_auto_full {c['fc2_skip_neg_auto_full'][0]} / {c['fc2_skip_neg_auto_full'][1]}")
        mt_tok += f" B12X_MOE_PREFILL_FAST_SUM_SKIP_NEG={sw['SUM_SKIP_NEG']}"
    if "FC1_M16" in sw and "fc1_m16_cuda" in c:
        mt_cnt += (f", fc1 m16_cuda {c['fc1_m16_cuda'][0]} / {c['fc1_m16_cuda'][1]}"
                   f", fc1 m16_sass {c['fc1_m16_sass'][0]} / {c['fc1_m16_sass'][1]}")
        mt_tok += f" B12X_MOE_PREFILL_FAST_FC1_M16={sw['FC1_M16']}"
    _rt_log(f"activation counters ({reason}; calls / rows): fc1 v10 {c['fc1_v10'][0]} / {c['fc1_v10'][1]}, fc1 v8-v9 {c['fc1_v8_v9'][0]} / {c['fc1_v8_v9'][1]}, "
            f"fc2 sum-items {c['fc2_sum_items'][0]} / {c['fc2_sum_items'][1]}, fc2 + topk_sum_kernel {c['fc2_topk_sum_kernel'][0]} / {c['fc2_topk_sum_kernel'][1]}{mt_cnt}; "
            f"switches now WS1={sw.get('WS1')} SUM_ITEMS={sw.get('SUM_ITEMS')} DISCARD={sw.get('SUM_DISCARD')} ROUTE_HINT={sw.get('SUM_ROUTE_HINT')}{mt_tok}"
            f" B12X_MOE_PREFILL_FAST_GRID1={_grid_eff('GRID1')} B12X_MOE_PREFILL_FAST_GRID2={_grid_eff('GRID2')}")


def _runtime_hooks() -> None:
    st = _RT_STATE
    if st["on"] is None:
        st["on"] = os.environ.get("VLLM_MOET_RUNTIME_AB", "0") == "1"
        st["stats_every"] = _env_int("VLLM_MOET_B12X_MOE_PREFILL_FAST_STATS_EVERY", 0)
        if st["on"] or _env_int("VLLM_MOET_B12X_MOE_PREFILL_FAST_FC_TEXT", 0) >= 1:
            fc_text_mask()  # the twins: which pinned texts stand in the loaded extension - once, before the first launch can use one
        sn = sum_skip_neg_mode()
        if sn > 0:
            _sn_label = {1: "on (always TX=3)", 2: "auto (TX=3 on n_valid < T_padded, TX=1 fc2_Nl2r on full chunks)"}.get(sn, str(sn))
            _rt_log(f"fc2 sum_skip_neg: active mode={_sn_label}")
        e_hk = _ext()
        if hasattr(e_hk, "get_fc1_m16") and int(e_hk.get_fc1_m16()) > 0:
            _m16 = int(e_hk.get_fc1_m16())
            _mr = int(os.environ.get("VLLM_MOET_B12X_MOE_PREFILL_FAST_FC1_M16_MAX_ROWS", "255"))
            _rt_log(f"fc1_m16: active mode={_m16} (max_rows={_mr}, W1_EVICT_FIRST={runtime_switches().get('W1_EVICT_FIRST', 0)})")
    if st["on"]:
        _runtime_ab_poll()
    st["calls"] += 1
    n = st["calls"]
    if n <= 4 or n % 64 == 0:  # a kernel's first launch is one of the first calls, or follows a switch: seen 64 calls later at the latest
        _occ_guard()
    if st["stats_every"] > 0 and n % st["stats_every"] == 0:
        _stats_line(f"every {st['stats_every']} calls, call {n}")
    if n % 64 == 0:
        try:
            m = os.stat(os.environ.get("VLLM_MOET_RUNTIME_STATS_FILE", "/dev/shm/vllm_moet_stats")).st_mtime_ns
        except OSError:
            m = None
        if m is not None and m != st["stats_mtime"]:
            st["stats_mtime"] = m
            _stats_line(f"on demand, call {n}")


def _rows_arg(x: torch.Tensor) -> torch.Tensor:
    if x.is_contiguous():
        return x
    if strided_rows_supported() and x.dim() == 2 and x.stride(1) == 1 and x.stride(0) % 4 == 0 and x.data_ptr() % 4 == 0:
        return x
    return x.contiguous()


def moe_prefill_fast(hidden: torch.Tensor | None, ids: torch.Tensor, weights: torch.Tensor, planes: dict, limit: float = 10.0,
                     n: int = N_INTERMEDIATE, route_out: torch.Tensor | None = None, out: torch.Tensor | None = None,
                     topk_sum: bool = True, cfg1: int | None = None, cfg2: int | None = None,
                     dynamic: int | None = None, grid1: int | None = None, grid2: int | None = None,
                     a_values: torch.Tensor | None = None, a_scales: torch.Tensor | None = None,
                     n_valid: int | None = None):
    cfg1 = _env_int("VLLM_MOET_B12X_MOE_PREFILL_FAST_CFG1", 0) if cfg1 is None else cfg1
    cfg2 = _env_int("VLLM_MOET_B12X_MOE_PREFILL_FAST_CFG2", 0) if cfg2 is None else cfg2
    dynamic = _env_int("VLLM_MOET_B12X_MOE_PREFILL_FAST_DYNAMIC", 1) if dynamic is None else dynamic
    _runtime_hooks()  # K-13: the runtime A/B poll (VLLM_MOET_RUNTIME_AB=1) and the activation-counter lines (task B); no-ops by default
    grid1 = _grid_eff("GRID1") if grid1 is None else grid1  # after the poll: the control file's cap, else the environment's
    grid2 = _grid_eff("GRID2") if grid2 is None else grid2
    ids = ids.to(torch.int32).contiguous()
    nv = -1
    if sum_skip_neg_auto_supported():
        if n_valid is not None:
            nv = int(n_valid)
        elif sum_skip_neg_mode() == 2:
            nv = _infer_n_valid(int(ids.shape[0]))
    args = (ids, weights.to(torch.float32).contiguous(), planes["w13"],
            planes["w13_sf"], planes["w2"], planes["w2_sf"],
            planes["alpha"].to(torch.float32).contiguous(),
            planes["input_global_scale"].to(torch.float32).contiguous(),
            planes["down_alpha"].to(torch.float32).contiguous(),
            planes["global_scale"].to(torch.float32).contiguous(), float(limit), int(n),
            route_out, out,
            bool(topk_sum), int(cfg1), int(cfg2), int(dynamic), int(grid1), int(grid2))
    if a_values is not None:
        if not prequant_rows_supported():
            raise RuntimeError("this build of the fast prefill MoE extension takes bf16 rows only (no a_values / a_scales entry)")
        assert a_scales is not None, "a_scales must come with a_values"
        if sum_skip_neg_auto_supported():
            return _ext().moe_prefill_fast(None if hidden is None else hidden.contiguous(), *args,
                                           _rows_arg(a_values), _rows_arg(a_scales), nv)
        return _ext().moe_prefill_fast(None if hidden is None else hidden.contiguous(), *args,
                                       _rows_arg(a_values), _rows_arg(a_scales))
    assert hidden is not None, "hidden (bf16 rows) or a_values + a_scales (pre-quantized rows)"
    if prequant_rows_supported():
        if sum_skip_neg_auto_supported():
            return _ext().moe_prefill_fast(hidden.contiguous(), *args, None, None, nv)
        return _ext().moe_prefill_fast(hidden.contiguous(), *args, None, None)
    return _ext().moe_prefill_fast(hidden.contiguous(), *args)


def supported(*, n: int, k: int, num_topk: int, experts: int, ids_dtype) -> bool:
    """The shapes the kernels handle: intermediate 576, hidden a multiple of 128 (>= 640), <= 512 experts, int32 ids."""
    return int(n) == N_INTERMEDIATE and int(k) % 128 == 0 and int(k) >= 640 and 1 <= int(experts) <= 512 and \
        1 <= int(num_topk) <= 64 and ids_dtype == torch.int32
