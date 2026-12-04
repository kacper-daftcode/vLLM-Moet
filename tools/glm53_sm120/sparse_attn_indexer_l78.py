# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Custom Sparse Attention Indexer layers."""

import torch

import vllm.envs as envs
from vllm import _custom_ops as ops
from vllm._aiter_ops import rocm_aiter_ops
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.config import get_current_vllm_config
from vllm.distributed import get_dcp_group
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.custom_op import CustomOp
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    get_fp8_min_max,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.deep_gemm import (
    fp8_fp4_mqa_logits,
    fp8_fp4_paged_mqa_logits,
    has_deep_gemm,
)
from vllm.utils.import_utils import has_cutedsl
from vllm.utils.torch_utils import (
    LayerNameType,
    _encode_layer_name,
    _resolve_layer_name,
    direct_register_custom_op,
)
from vllm.v1.attention.backends.mla.indexer import (
    DeepseekV32IndexerMetadata,
)
from vllm.v1.attention.ops.common import pack_seq_triton, unpack_seq_triton
from vllm.v1.worker.workspace import current_workspace_manager

logger = init_logger(__name__)

RADIX_TOPK_WORKSPACE_SIZE = 1024 * 1024

# MXFP4 layout: 2 values packed per byte, ue8m0 (1-byte) scale per block of 32.
MXFP4_BLOCK_SIZE = 32


# TQ_IDXSPLIT: the prefill scoring of the sparse indexer once per TP group instead of once per TP rank.
# The indexer's projections and key cache are replicated over a TP group, so every rank scores all rows of a prefill
# step against the whole context and finds the same top-k. With
#   VLLM_TQ_INDEXER_TP_SPLIT=<D>        (an integer >= 1; unset or empty = this block does nothing at all)
# a chunk group of the metadata builder (the requests whose keys share one workspace, cut into row pieces) whose
# context is at least D tokens per request is scored by QUARTERS of its rows: rank r of W scores the rows
# [floor(M r / W), floor(M (r+1) / W)) of the group's M rows - with the image's own two kernel calls, on contiguous
# row ranges inside the builder's pieces and a W-th of their size - and ONE all-gather on the TP group's PyNccl
# communicator (the one that carries the all-reduces) brings every rank's top-k rows into every rank's buffer.
# Never: the decode branch, a call while the stream is captured into a CUDA graph, FP4 keys, TP size 1,
# or DCP >= TP (no replica pair to split). When 1 < DCP < TP with contiguous DCP groups inside TP
# (e.g. TP=4, DCP=2: replicas [0,1] and [2,3]), each replica scores 1/(TP/DCP) of the rows, runs
# _merge_dcp_topk_global inside its DCP group, and one TP all-gather brings all final rows together.
#   VLLM_TQ_INDEXER_TP_SPLIT_CHECK=<N>  for the first N forward passes with a split group (per model) every rank
#                                       also scores the group the image's way and logs one line of the comparison;
#                                       <N>+ = N passes again each time the context has doubled (D..2D, 2D..4D, ...).
# A malformed value of either = the split is OFF with one WARNING line per worker; nothing here raises.
import os as _tq_os
import re as _tq_re

from vllm.distributed.parallel_state import get_tp_group as _tq_get_tp_group

_TQ_IDXSPLIT_VAR = "VLLM_TQ_INDEXER_TP_SPLIT"
_TQ_IDXSPLIT_CHECK_VAR = "VLLM_TQ_INDEXER_TP_SPLIT_CHECK"
_TQ_IDXSPLIT_CHECK_BLOCK = 512  # rows the self-check compares at a time


def _tq_idxsplit_show(value) -> str:
    """a value for a log line: short, and never one of the two words the stack's alert cron greps the log for"""
    shown = repr(str(value)[:48])
    if "ERROR" in shown or "Traceback" in shown:
        shown = ".".join(shown)
    return shown


def _tq_idxsplit_parse(environ):
    """-> (context threshold in tokens or None, self-check forward passes, per doubling of the context?, what is
    wrong or None); never raises"""
    try:
        raw = environ.get(_TQ_IDXSPLIT_VAR)
        raw_check = environ.get(_TQ_IDXSPLIT_CHECK_VAR)
        if raw is None or raw == "":
            if raw_check is None or raw_check == "":
                return None, 0, False, None
            return None, 0, False, "%s is set but %s is not" % (
                _TQ_IDXSPLIT_CHECK_VAR,
                _TQ_IDXSPLIT_VAR,
            )
        if _tq_re.fullmatch(r"[0-9]{1,9}", raw) is None or int(raw) < 1:
            return None, 0, False, (
                "%s=%s is not an integer >= 1 (tokens of context)"
                % (_TQ_IDXSPLIT_VAR, _tq_idxsplit_show(raw))
            )
        check, bands = 0, False
        if raw_check is not None and raw_check != "":
            if _tq_re.fullmatch(r"[0-9]{1,6}\+?", raw_check) is None:
                return None, 0, False, (
                    "%s=%s is not N or N+ with an integer N >= 0 (forward passes)"
                    % (_TQ_IDXSPLIT_CHECK_VAR, _tq_idxsplit_show(raw_check))
                )
            bands = raw_check.endswith("+")
            check = int(raw_check.rstrip("+"))
        return int(raw), check, bands, None
    except Exception:  # noqa: BLE001 - fail closed
        return None, 0, False, "the variables could not be read"


(
    _TQ_IDXSPLIT_DEPTH,
    _TQ_IDXSPLIT_CHECK,
    _TQ_IDXSPLIT_CHECK_BANDS,
    _TQ_IDXSPLIT_WRONG,
) = _tq_idxsplit_parse(_tq_os.environ)
# the state of this process (one TP rank): None = the split is not on here, and then nothing below is ever called
_TQ_IDXSPLIT = None
_tq_idxsplit_said = False
# a model's top-k buffer (its address) -> the names of that model's indexer layers, in the order they are called
_tq_idxsplit_layers: dict[int, list[str]] = {}


class _TqIdxSplit:
    """what the TP split is in this process; it exists only where the split is ON"""

    def __init__(
        self,
        depth,
        check,
        bands,
        tp,
        pynccl,
        dcp_world=1,
        dcp_rank=0,
        replica_id=None,
        n_replicas=None,
    ):
        self.depth = depth  # a chunk group is split from this many tokens of context per request
        self.world = int(tp.world_size)
        self.rank = int(tp.rank_in_group)
        self.dcp_world = int(dcp_world)
        self.dcp_rank = int(dcp_rank)
        self.n_replicas = int(
            n_replicas if n_replicas is not None else self.world // self.dcp_world
        )
        self.replica_id = int(
            replica_id if replica_id is not None else self.rank // self.dcp_world
        )
        self.tp = tp
        self.pynccl = pynccl  # None on CPU: torch.distributed's group carries the gather
        self.check = check  # forward passes to self-check, per model (0 = no self-check)
        self.check_asked = check
        self.bands = bands  # the passes count anew in every doubling of the context
        self.left: dict[tuple[int, int], int] = {}  # (model, band) -> passes left
        self.acc: dict[int, "_TqIdxSplitCheck"] = {}  # model -> the pass under way
        self.gathers = 0  # all-gathers issued by this process


class _TqIdxSplitCheck:
    """the self-check of one forward pass of one model on this rank"""

    def __init__(self, key, meta, number, band0):
        self.key = key
        self.meta = meta  # the pass's prefill metadata: one object for all its layers
        self.number = number
        self.band0 = band0  # the context from which this pass's count runs
        self.layers = 0
        self.groups = 0
        self.rows = 0
        self.mine = 0
        self.context = 0
        self.counts = None  # device tensor: rows in the same order, differing (mine), differing (others'), ties
        self.worst = None  # device scalar: the largest score difference of a differing row


def _tq_idxsplit_register(op) -> None:
    """Called at the end of SparseAttnIndexer.__init__. With the variable unset: nothing. Else it notes the layer
    (for the self-check's one line per forward pass) and, once per process, decides whether the split is on in
    this worker and says so in ONE log line. Never raises."""
    global _TQ_IDXSPLIT, _tq_idxsplit_said
    if _TQ_IDXSPLIT_DEPTH is None and _TQ_IDXSPLIT_WRONG is None:
        return
    try:
        buf = op.topk_indices_buffer
        if buf is not None:
            _tq_idxsplit_layers.setdefault(int(buf.data_ptr()), []).append(
                str(op.k_cache.prefix)
            )
    except Exception:  # noqa: BLE001
        pass
    if _tq_idxsplit_said:
        return
    _tq_idxsplit_said = True
    try:
        if _TQ_IDXSPLIT_WRONG is not None:
            logger.warning(
                "TQ_IDXSPLIT: OFF (the indexer runs as the image's): %s",
                _TQ_IDXSPLIT_WRONG,
            )
            return
        tp = _tq_get_tp_group()
        world = int(tp.world_size)
        rank = int(tp.rank_in_group)
        dcp_world = int(op.dcp_world_size)
        dcp_rank = int(op.dcp_rank)
        n_replicas = world // dcp_world if dcp_world >= 1 and world % dcp_world == 0 else 0
        replica_id = rank // dcp_world if dcp_world >= 1 else 0
        pynccl = getattr(getattr(tp, "device_communicator", None), "pynccl_comm", None)
        carrier = "torch.distributed, CPU"
        why = None
        if world < 2:
            why = "tensor-parallel size %d" % world
        elif dcp_world < 1 or world % dcp_world != 0:
            why = "TP size %d is not divisible by DCP size %d" % (world, dcp_world)
        elif n_replicas < 2:
            why = (
                "decode-context-parallel size %d already spans all %d TP ranks "
                "(no replica pair to split)" % (dcp_world, world)
            )
        elif dcp_world > 1:
            dcp_grp = get_dcp_group()
            tp_ranks = list(getattr(tp, "ranks", ()))
            dcp_ranks = list(getattr(dcp_grp, "ranks", ()))
            if (
                int(dcp_grp.world_size) != dcp_world
                or int(dcp_grp.rank_in_group) != dcp_rank
                or (
                    tp_ranks
                    and dcp_ranks
                    and tp_ranks[replica_id * dcp_world : (replica_id + 1) * dcp_world]
                    != dcp_ranks
                )
            ):
                why = (
                    "non-contiguous DCP rank layout within TP group "
                    "(tp=%s dcp=%s)" % (tp_ranks, dcp_ranks)
                )
        if why is None:
            if op.use_fp4_cache:
                why = "FP4 keys"
            elif current_platform.is_cuda():
                if pynccl is None or getattr(pynccl, "disabled", True):
                    why = "the TP group has no PyNccl communicator"
                carrier = "NCCL, the communicator of the TP all-reduces"
            elif current_platform.is_xpu() or current_platform.is_rocm():
                why = "not a CUDA platform"
            else:
                pynccl = None  # no accelerator (the CPU proofs)
        if why is not None:
            logger.info(
                "TQ_IDXSPLIT: %s=%d: OFF in this worker (%s): the indexer runs as "
                "the image's",
                _TQ_IDXSPLIT_VAR,
                _TQ_IDXSPLIT_DEPTH,
                why,
            )
            return
        state = _TqIdxSplit(
            _TQ_IDXSPLIT_DEPTH,
            _TQ_IDXSPLIT_CHECK,
            _TQ_IDXSPLIT_CHECK_BANDS,
            tp,
            pynccl,
            dcp_world=dcp_world,
            dcp_rank=dcp_rank,
            replica_id=replica_id,
            n_replicas=n_replicas,
        )
        logger.info(
            "TQ_IDXSPLIT: %s=%d: ON, TP rank %d of %d (DCP %d/%d, replica %d of %d): "
            "a prefill chunk group with at least %d tokens of context per request is "
            "scored on replica %d's share of the rows only and the top-%d rows come "
            "back by one all-gather per group and indexer layer (%s); "
            "self-check of the first %d forward passes%s (%s)",
            _TQ_IDXSPLIT_VAR,
            state.depth,
            state.rank,
            state.world,
            state.dcp_rank,
            state.dcp_world,
            state.replica_id,
            state.n_replicas,
            state.depth,
            state.replica_id,
            op.topk_tokens,
            carrier,
            state.check,
            " of every doubling of the context" if state.bands else "",
            _TQ_IDXSPLIT_CHECK_VAR,
        )
        _TQ_IDXSPLIT = state
    except Exception as exc:  # noqa: BLE001
        _TQ_IDXSPLIT = None
        logger.warning(
            "TQ_IDXSPLIT: OFF (the indexer runs as the image's): it could not be "
            "set up (%s)",
            _tq_idxsplit_show(type(exc).__name__),
        )


def _tq_idxsplit_score(
    chunk, row0, row1, q_quant, weights, k_quant, k_scale, out, topk_tokens
):
    """The image's scoring and top-k (its two calls of the FP8 path) for the token rows [row0, row1) of the step,
    which lie inside `chunk`; out: [row1 - row0, topk_tokens] int32, contiguous. -> (scores, the rows' starts)"""
    lo, hi = row0 - chunk.token_start, row1 - chunk.token_start
    cu_seqlen_ks = chunk.cu_seqlen_ks[lo:hi]
    cu_seqlen_ke = chunk.cu_seqlen_ke[lo:hi]
    logits = fp8_fp4_mqa_logits(
        (q_quant[row0:row1], None),
        (k_quant, k_scale.view(torch.float32).squeeze(-1)),
        weights[row0:row1],
        cu_seqlen_ks,
        cu_seqlen_ke,
        clean_logits=False,
    )
    ops.top_k_per_row_prefill(
        logits,
        cu_seqlen_ks,
        cu_seqlen_ke,
        out,
        logits.shape[0],
        logits.stride(0),
        logits.stride(1),
        topk_tokens,
    )
    return logits, cu_seqlen_ks


def _tq_idxsplit_all_gather(state, recv, send, per) -> None:
    """every rank's `send` ([per, topk] int32) into `recv` ([world * per, topk]), in rank order"""
    state.gathers += 1
    if state.pynccl is not None:
        if state.pynccl.disabled:  # its all_gather would return without a word
            raise RuntimeError(
                "TQ_IDXSPLIT: the TP group's PyNccl communicator is gone"
            )
        # ncclAllGather on the TP group's PyNccl communicator, on the current stream
        state.pynccl.all_gather(recv, send)
    else:
        # CPU (the proofs): the TP coordinator's torch.distributed group (gloo)
        torch.distributed.all_gather(
            [recv[j * per : (j + 1) * per] for j in range(state.world)],
            send,
            group=state.tp.device_group,
        )


def _tq_idxsplit_check_begin(state, topk_indices_buffer, meta, context):
    """the self-check of this forward pass (whose deepest split group has `context` tokens), or None when this
    model's N passes (of this doubling of the context, with N+) are done"""
    key = int(topk_indices_buffer.data_ptr())
    acc = state.acc.get(key)
    if acc is not None and acc.meta is not meta:
        # a pass that did not reach its last indexer layer: say what there is
        _tq_idxsplit_check_emit(state, acc)
        acc = None
    if acc is None:
        band = 0
        if state.bands:
            band = max(0, (context // state.depth).bit_length() - 1)
        left = state.left.get((key, band), state.check)
        if left <= 0:
            return None
        state.left[(key, band)] = left - 1
        acc = _TqIdxSplitCheck(
            key, meta, state.check_asked - left + 1, state.depth << band
        )
        state.acc[key] = acc
    return acc


def _tq_idxsplit_compare(acc, gathered, own, logits, row_starts, row0, mine0, mine1):
    """gathered, own: [n, topk] int32 rows of request positions (-1 = none) for the token rows row0 .. row0 + n;
    logits: this rank's scores of those rows; nothing here reads a value back to the host"""
    n = gathered.shape[0]
    same_order = (gathered == own).all(dim=1)
    same_set = (
        torch.sort(gathered, dim=1).values == torch.sort(own, dim=1).values
    ).all(dim=1)
    # the two selections' scores as THIS rank scored them, each sorted: equal sets, or sets that differ only
    # among equal scores, give the same sorted scores
    base = row_starts.to(torch.int64).unsqueeze(1)
    last = logits.shape[1] - 1
    col = (gathered.to(torch.int64).clamp_(min=0) + base).clamp_(max=last)
    s_gathered = torch.gather(logits, 1, col).masked_fill_(gathered < 0, float("-inf"))
    col = (own.to(torch.int64).clamp_(min=0) + base).clamp_(max=last)
    s_own = torch.gather(logits, 1, col).masked_fill_(own < 0, float("-inf"))
    s_gathered = torch.sort(s_gathered, dim=1, descending=True).values
    s_own = torch.sort(s_own, dim=1, descending=True).values
    diff = torch.where(
        s_gathered == s_own, torch.zeros_like(s_own), (s_gathered - s_own).abs()
    ).amax(dim=1)
    rows = torch.arange(row0, row0 + n, device=gathered.device)
    mine = (rows >= mine0) & (rows < mine1)
    differ = ~same_set
    counts = torch.stack(
        [
            same_order.sum(),
            (differ & mine).sum(),
            (differ & ~mine).sum(),
            (differ & (diff == 0)).sum(),
        ]
    )
    worst = torch.where(differ, diff, torch.zeros_like(diff)).max()
    acc.counts = counts if acc.counts is None else acc.counts + counts
    acc.worst = worst if acc.worst is None else torch.maximum(acc.worst, worst)
    acc.rows += n
    acc.mine += max(0, min(mine1, row0 + n) - max(mine0, row0))


def _tq_idxsplit_check_group(
    acc,
    pieces,
    group0,
    num_rows,
    mine0,
    mine1,
    q_quant,
    weights,
    k_quant,
    k_scale,
    topk_indices_buffer,
    topk_tokens,
) -> None:
    """the image's scoring of the WHOLE group on this rank (its pieces, into a scratch buffer), compared with the
    gathered rows that stand in topk_indices_buffer"""
    own = topk_indices_buffer.new_full((num_rows, topk_tokens), -1)
    for chunk in pieces:
        lo, hi = chunk.token_start - group0, chunk.token_end - group0
        logits, row_starts = _tq_idxsplit_score(
            chunk,
            chunk.token_start,
            chunk.token_end,
            q_quant,
            weights,
            k_quant,
            k_scale,
            own[lo:hi],
            topk_tokens,
        )
        for x in range(0, hi - lo, _TQ_IDXSPLIT_CHECK_BLOCK):
            y = min(x + _TQ_IDXSPLIT_CHECK_BLOCK, hi - lo)
            row0 = chunk.token_start + x
            _tq_idxsplit_compare(
                acc,
                topk_indices_buffer[row0 : row0 + (y - x), :topk_tokens],
                own[lo + x : lo + y],
                logits[x:y],
                row_starts[x:y],
                row0,
                mine0,
                mine1,
            )
    acc.groups += 1


def _tq_idxsplit_check_emit(state, acc) -> None:
    """ONE line for a forward pass of one model on this rank (the only place that reads the comparison back);
    never raises"""
    state.acc.pop(acc.key, None)
    try:
        names = _tq_idxsplit_layers.get(acc.key)
        counts = (
            [0, 0, 0, 0]
            if acc.counts is None
            else [int(v) for v in acc.counts.tolist()]
        )
        worst = 0.0 if acc.worst is None else float(acc.worst)
        logger.info(
            "TQ_IDXSPLIT check %d/%d from %d tokens, TP rank %d of %d: indexer "
            "layers %d of %d, chunk groups %d, rows compared %d (scored here in the "
            "split: %d), context <= %d tokens: rows whose top-k set differs: mine "
            "%d, others %d (of them only among equal scores: %d), largest score "
            "difference %.9g; rows in the same order %d",
            acc.number,
            state.check_asked,
            acc.band0,
            state.rank,
            state.world,
            acc.layers,
            len(names) if names else 0,
            acc.groups,
            acc.rows,
            acc.mine,
            acc.context,
            counts[1],
            counts[2],
            counts[3],
            worst,
            counts[0],
        )
    except Exception as exc:  # noqa: BLE001 - the check never stops the server
        state.check = 0
        logger.warning(
            "TQ_IDXSPLIT check: stopped, its line could not be made (%s); the split "
            "goes on",
            _tq_idxsplit_show(type(exc).__name__),
        )


def _tq_idxsplit_prefill(
    state,
    k_cache_prefix,
    prefill_metadata,
    kv_cache,
    q_quant,
    q_scale,
    weights,
    k_quant_full,
    k_scale_full,
    topk_indices_buffer,
    topk_tokens,
    use_fp4_cache,
    dcp_world_size,
    dcp_rank=0,
    cp_kv_cache_interleave_size=1,
):
    """Scores the chunk groups of this step that the split takes - this rank's replica group scores its 1/n_replicas
    share of the rows (with DCP merge inside each replica when dcp_world_size > 1) and brings every rank's rows into
    topk_indices_buffer by one TP all-gather per group. Returns the ids of the chunks it has done or None."""
    if dcp_world_size != state.dcp_world or use_fp4_cache or q_scale is not None:
        return None
    if (
        len(_tq_idxsplit_layers.get(int(topk_indices_buffer.data_ptr()), ())) <= 1
        and _tq_os.environ.get("VLLM_TQ_INDEXER_TP_SPLIT_DRAFT", "0") != "1"
    ):
        return None
    chunks = prefill_metadata.chunks
    # the builder's groups: a chunk that gathers its requests' keys, then its further row pieces
    groups = []
    first = -1
    for i, chunk in enumerate(chunks):
        if not chunk.skip_kv_gather:
            if first >= 0:
                groups.append((first, i))
            first = i
        elif first < 0:
            return None
    if first >= 0:
        groups.append((first, len(chunks)))
    todo = []
    for first, end in groups:
        head = chunks[first]
        context = head.total_seq_lens
        if (
            context < state.depth * max(1, head.num_reqs)
            or chunks[end - 1].token_end <= head.token_start
        ):
            continue
        if dcp_world_size == 1:
            if (
                head.local_total_seq_lens != context
                or head.max_local_total_seq_lens != context
            ):
                continue
        elif head.max_local_total_seq_lens <= 0:
            continue
        whole = True
        for i in range(first + 1, end):
            if (
                chunks[i].token_start != chunks[i - 1].token_end
                or chunks[i].total_seq_lens != context
                or (
                    dcp_world_size > 1
                    and (
                        chunks[i].max_local_total_seq_lens
                        != head.max_local_total_seq_lens
                        or chunks[i].local_total_seq_lens != head.local_total_seq_lens
                    )
                )
            ):
                whole = False
                break
        if whole:
            todo.append((first, end))
    if not todo:
        return None
    if q_quant.is_cuda and torch.cuda.is_current_stream_capturing():
        return None  # never inside a CUDA graph capture: the image's lines
    world, rank = state.world, state.rank
    n_rep, rep_id = state.n_replicas, state.replica_id
    max_logits_elems = envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB * 1024 * 1024 // 4
    acc = None
    if state.check and dcp_world_size == 1:
        acc = _tq_idxsplit_check_begin(
            state,
            topk_indices_buffer,
            prefill_metadata,
            max(chunks[first].total_seq_lens for first, _ in todo),
        )
    done = set()
    for first, end in todo:
        head = chunks[first]
        context = head.total_seq_lens
        k_len = head.max_local_total_seq_lens if dcp_world_size > 1 else context
        group0 = head.token_start
        num_rows = chunks[end - 1].token_end - group0
        k_quant = k_quant_full[:k_len]
        k_scale = k_scale_full[:k_len]
        if head.local_total_seq_lens > 0:
            ops.cp_gather_indexer_k_quant_cache(
                kv_cache,
                k_quant,
                k_scale,
                head.block_table,
                head.local_cu_seq_lens,
            )
        # Replica row range [rep0, rep1) (equal across all dcp_world ranks in this replica),
        # and this TP rank's contiguous TP-gather sub-slice [mine0, mine1) inside [rep0, rep1).
        rep0 = group0 + (num_rows * rep_id) // n_rep
        rep1 = group0 + (num_rows * (rep_id + 1)) // n_rep
        mine0 = group0 + (num_rows * rank) // world
        mine1 = group0 + (num_rows * (rank + 1)) // world
        per = -(-num_rows // world)
        # Size logits step from k_len (identical across all DCP ranks in this replica) so every
        # DCP rank executes the exact same sequence of _merge_dcp_topk_global collectives.
        step = -(-max(1, max_logits_elems // max(1, k_len)) // n_rep)
        step = -(-step // 4) * 4
        send = topk_indices_buffer.new_full((per, topk_tokens), -1)
        if dcp_world_size == 1:
            rep_out = send
        else:
            rep_out = topk_indices_buffer.new_full((rep1 - rep0, topk_tokens), -1)
        for i in range(first, end):
            chunk = chunks[i]
            row = max(rep0, chunk.token_start)
            stop = min(rep1, chunk.token_end)
            while row < stop:
                nxt = min(row + step, stop)
                sub_out = rep_out[row - rep0 : nxt - rep0]
                if head.local_total_seq_lens == 0:
                    lo, hi = row - chunk.token_start, nxt - chunk.token_start
                    logits = q_quant.new_empty((nxt - row, 0), dtype=torch.float32)
                    cu_ks = chunk.cu_seqlen_ks[lo:hi]
                    sub_out.fill_(-1)
                else:
                    logits, cu_ks = _tq_idxsplit_score(
                        chunk,
                        row,
                        nxt,
                        q_quant,
                        weights,
                        k_quant,
                        k_scale,
                        sub_out,
                        topk_tokens,
                    )
                if dcp_world_size > 1:
                    _merge_dcp_topk_global(
                        logits,
                        sub_out,
                        topk_tokens,
                        dcp_rank,
                        dcp_world_size,
                        cp_kv_cache_interleave_size,
                        row_starts=cu_ks,
                    )
                row = nxt
            done.add(id(chunk))
        if dcp_world_size > 1 and mine1 > mine0:
            send[: mine1 - mine0] = rep_out[mine0 - rep0 : mine1 - rep0]
        dest = topk_indices_buffer[group0 : group0 + num_rows, :topk_tokens]
        direct = num_rows % world == 0 and dest.is_contiguous()
        recv = (
            dest
            if direct
            else topk_indices_buffer.new_empty((world * per, topk_tokens))
        )
        _tq_idxsplit_all_gather(state, recv, send, per)
        if not direct:
            for j in range(world):
                lo, hi = (num_rows * j) // world, (num_rows * (j + 1)) // world
                if hi > lo:
                    dest[lo:hi] = recv[j * per : j * per + (hi - lo)]
        if acc is not None:
            try:
                _tq_idxsplit_check_group(
                    acc,
                    chunks[first:end],
                    group0,
                    num_rows,
                    mine0,
                    mine1,
                    q_quant,
                    weights,
                    k_quant,
                    k_scale,
                    topk_indices_buffer,
                    topk_tokens,
                )
                acc.context = max(acc.context, context)
            except Exception as exc:  # noqa: BLE001 - the check never stops the server
                state.check = 0
                state.acc.pop(acc.key, None)
                acc = None
                logger.warning(
                    "TQ_IDXSPLIT check: stopped, it could not compare (%s); the "
                    "split goes on",
                    _tq_idxsplit_show(type(exc).__name__),
                )
    if acc is not None:
        acc.layers += 1
        names = _tq_idxsplit_layers.get(acc.key)
        if not names or k_cache_prefix not in names or k_cache_prefix == names[-1]:
            _tq_idxsplit_check_emit(state, acc)  # the model's last indexer layer
    return done


def _assert_cutedsl_dcp_merge_supported(
    logits: torch.Tensor,
    topk_indices: torch.Tensor,
    k: int,
) -> None:
    # The DCP merge only supports the CuteDSL path (Triton pack kernel + CuteDSL
    # stable-topk selector); there is no PyTorch fallback. The first cut targets
    # Blackwell/Hopper with index_topk in (512, 1024, 2048) (the selector's radix
    # sizing); the Triton pack itself has no shape/topk constraints.
    if not has_cutedsl():
        raise RuntimeError(
            "DCP sparse-indexer merge requires CuteDSL; install it or disable DCP."
        )
    if logits.device.type != "cuda":
        raise RuntimeError("DCP sparse-indexer merge requires CUDA tensors.")
    if logits.dtype != torch.float32 or topk_indices.dtype != torch.int32:
        raise RuntimeError(
            "DCP sparse-indexer merge requires fp32 logits and int32 indices."
        )
    if k not in (512, 1024, 2048):
        raise RuntimeError(
            f"DCP sparse-indexer merge requires index_topk in (512, 1024, 2048); "
            f"got {k}."
        )


def _merge_dcp_topk_global(
    logits: torch.Tensor,
    topk_indices: torch.Tensor,
    topk_tokens: int,
    dcp_rank: int,
    dcp_world_size: int,
    cp_interleave: int,
    row_starts: torch.Tensor | None = None,
) -> None:
    """Merge each DCP rank's local top-K into the global top-K.

    ``topk_indices`` are this rank's local top-K positions into its 1/N KV
    shard. A token in the global top-K must also be in its owning rank's local
    top-K (at most ``topk_tokens - 1`` tokens rank globally above it, hence at
    most that many on its own rank), so exchanging only the per-rank local
    candidates is exact -- equivalent to all-gathering the full logit matrix,
    but it ships ``dcp_world_size * topk_tokens`` candidates instead of the whole
    score row. Overwrites ``topk_indices`` with global token ids (``-1`` for
    padding); the attention backend localizes them back to physical slots per
    rank.
    """
    if dcp_world_size <= 1:
        return

    # CuteDSL-only path (no PyTorch fallback): Triton-pack each rank's
    # (score, global_id) candidates on-device, all-gather, then the CuteDSL
    # stable-topk selector.
    _assert_cutedsl_dcp_merge_supported(logits, topk_indices, topk_tokens)
    from vllm.model_executor.kernels.attention.dsa.dcp_indexer_cutedsl import (
        pack_dcp_topk_candidates_cutedsl,
        stable_topk_from_gathered_candidates_cutedsl,
    )

    packed = torch.empty(
        (*topk_indices.shape, 2),
        dtype=torch.float32,
        device=topk_indices.device,
    )
    pack_dcp_topk_candidates_cutedsl(
        logits,
        topk_indices,
        packed,
        dcp_rank,
        dcp_world_size,
        cp_interleave,
        row_starts,
    )
    gathered = get_dcp_group().all_gather(packed, dim=1)
    stable_topk_from_gathered_candidates_cutedsl(
        gathered, topk_tokens, out=topk_indices
    )


@triton.jit
def _fused_indexer_q_rope_quant_kernel(
    positions,
    q,
    q_s0,
    q_s1,
    cos_sin_cache,
    cos_sin_s0,
    q_fp8,
    q_fp8_s0,
    q_fp8_s1,
    weights,
    weights_s0,
    weights_s1,
    weights_out,
    weights_out_s0,
    weights_out_s1,
    softmax_scale,
    head_scale,
    fp8_min: tl.constexpr,
    fp8_max: tl.constexpr,
    is_neox: tl.constexpr,
):
    token = tl.program_id(0)
    head = tl.program_id(1)
    offs32 = tl.arange(0, 32)
    offs64 = tl.arange(0, 64)

    pos = tl.load(positions + token)
    cos = tl.load(cos_sin_cache + pos * cos_sin_s0 + offs32).to(tl.float32)
    sin = tl.load(cos_sin_cache + pos * cos_sin_s0 + 32 + offs32).to(tl.float32)
    q_base = q + token * q_s0 + head * q_s1
    out_base = q_fp8 + token * q_fp8_s0 + head * q_fp8_s1

    if is_neox:
        # NeoX layout, x0 = q[0:32], x1 = q[32:64]
        x0 = tl.load(q_base + offs32).to(tl.float32)
        x1 = tl.load(q_base + 32 + offs32).to(tl.float32)
    else:
        # interleaved layout
        # x0 = q[0, 2, 4, ...], x1 = q[1, 3, 5, ...]
        x0 = tl.load(q_base + offs32 * 2).to(tl.float32)
        x1 = tl.load(q_base + offs32 * 2 + 1).to(tl.float32)
    r0 = (x0 * cos - x1 * sin).to(tl.bfloat16).to(tl.float32)
    r1 = (x1 * cos + x0 * sin).to(tl.bfloat16).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(r0)), tl.max(tl.abs(r1)))

    q_nope = tl.load(q_base + 64 + offs64).to(tl.float32)
    amax = tl.maximum(amax, tl.max(tl.abs(q_nope)))
    scale_raw = tl.maximum(amax, 1e-10) * (1.0 / fp8_max)
    # e8m0 format
    q_scale = tl.math.exp2(tl.ceil(tl.log2(scale_raw)))

    if is_neox:
        tl.store(
            out_base + offs32,
            tl.clamp(r0 / q_scale, fp8_min, fp8_max).to(q_fp8.dtype.element_ty),
        )
        tl.store(
            out_base + 32 + offs32,
            tl.clamp(r1 / q_scale, fp8_min, fp8_max).to(q_fp8.dtype.element_ty),
        )
    else:
        tl.store(
            out_base + offs32 * 2,
            tl.clamp(r0 / q_scale, fp8_min, fp8_max).to(q_fp8.dtype.element_ty),
        )
        tl.store(
            out_base + offs32 * 2 + 1,
            tl.clamp(r1 / q_scale, fp8_min, fp8_max).to(q_fp8.dtype.element_ty),
        )
    tl.store(
        out_base + 64 + offs64,
        tl.clamp(q_nope / q_scale, fp8_min, fp8_max).to(q_fp8.dtype.element_ty),
    )

    weight = tl.load(weights + token * weights_s0 + head * weights_s1).to(tl.float32)
    tl.store(
        weights_out + token * weights_out_s0 + head * weights_out_s1,
        weight * q_scale * softmax_scale * head_scale,
    )


def fused_indexer_q_rope_quant(
    positions: torch.Tensor,
    q: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    weights: torch.Tensor,
    softmax_scale: float,
    head_scale: float,
    is_neox: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    assert current_platform.is_cuda()
    assert q.dtype == torch.bfloat16
    assert q.shape[-1] == 128
    assert cos_sin_cache.shape[-1] == 64
    assert weights.shape == q.shape[:2]

    q_fp8 = torch.empty_like(q, dtype=current_platform.fp8_dtype())
    weights_out = torch.empty_like(weights, dtype=torch.float32)
    fp8_min, fp8_max = get_fp8_min_max()
    _fused_indexer_q_rope_quant_kernel[(q.shape[0], q.shape[1])](
        positions,
        q,
        q.stride(0),
        q.stride(1),
        cos_sin_cache,
        cos_sin_cache.stride(0),
        q_fp8,
        q_fp8.stride(0),
        q_fp8.stride(1),
        weights,
        weights.stride(0),
        weights.stride(1),
        weights_out,
        weights_out.stride(0),
        weights_out.stride(1),
        softmax_scale,
        head_scale,
        fp8_min=fp8_min,
        fp8_max=fp8_max,
        is_neox=is_neox,
        num_warps=1,
    )
    return q_fp8, weights_out


def _gather_workspace_shapes(
    total_seq_lens: int,
    head_dim: int,
    fp8_dtype: torch.dtype,
    use_fp4_cache: bool,
) -> tuple[tuple[tuple[int, int], torch.dtype], tuple[tuple[int, int], torch.dtype]]:
    """Return ((values_shape, values_dtype), (scales_shape, scales_dtype)) for
    the K-gather workspace. FP8 path: (T, head_dim) fp8 + (T, 4) uint8 fp32
    scales. MXFP4 path: (T, head_dim // 2) uint8 packed mxfp4 +
    (T, head_dim // MXFP4_BLOCK_SIZE) uint8 ue8m0 scales."""
    if use_fp4_cache:
        return (
            ((total_seq_lens, head_dim // 2), torch.uint8),
            ((total_seq_lens, head_dim // MXFP4_BLOCK_SIZE), torch.uint8),
        )
    return (
        ((total_seq_lens, head_dim), fp8_dtype),
        ((total_seq_lens, 4), torch.uint8),
    )


def kv_cache_as_quant_view(
    kv_cache: torch.Tensor,
    head_dim: int,
    use_fp4_cache: bool,
) -> torch.Tensor:
    """4D ``[num_blocks, block_size, 1, head_width]`` view expected by
    DeepGEMM, from the 3D indexer kv-cache allocation."""
    if use_fp4_cache:
        assert kv_cache.ndim == 3 and kv_cache.dtype == torch.uint8
        num_blocks, block_size, _ = kv_cache.shape
        page_bytes = int(kv_cache.stride(0))
        fp4_bytes = head_dim // 2 + head_dim // MXFP4_BLOCK_SIZE
        return torch.as_strided(
            kv_cache,
            size=(num_blocks, block_size, 1, fp4_bytes),
            stride=(page_bytes, fp4_bytes, fp4_bytes, 1),
        )
    return kv_cache.unsqueeze(-2)


@eager_break_during_capture
def sparse_attn_indexer(
    hidden_states: torch.Tensor,
    k_cache_prefix: LayerNameType,
    kv_cache: torch.Tensor,
    q_quant: torch.Tensor,
    q_scale: torch.Tensor | None,
    k: torch.Tensor,
    weights: torch.Tensor,
    quant_block_size: int,
    scale_fmt: str | None,
    topk_tokens: int,
    head_dim: int,
    max_model_len: int,
    total_seq_lens: int,
    topk_indices_buffer: torch.Tensor,
    skip_k_cache_insert: bool,
    use_fp4_cache: bool = False,
    dcp_rank: int = 0,
    dcp_world_size: int = 1,
    cp_kv_cache_interleave_size: int = 1,
    skip_topk_buffer_clear: bool = False,
) -> torch.Tensor:
    # careful! this will be None in dummy run
    attn_metadata = get_forward_context().attn_metadata
    fp8_dtype = current_platform.fp8_dtype()
    k_cache_prefix = _resolve_layer_name(k_cache_prefix)

    # assert isinstance(attn_metadata, dict)
    if not isinstance(attn_metadata, dict):
        # Reserve workspace for indexer during profiling run
        values_spec, scales_spec = _gather_workspace_shapes(
            total_seq_lens, head_dim, fp8_dtype, use_fp4_cache
        )
        current_workspace_manager().get_simultaneous(
            values_spec,
            scales_spec,
            ((RADIX_TOPK_WORKSPACE_SIZE,), torch.uint8),
        )

        # Dummy allocation to simulate for peak logits tensor memory during inference.
        # FP8 elements so elements == bytes
        max_logits_elems = envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB * 1024 * 1024
        _ = torch.empty(
            max_logits_elems, dtype=torch.uint8, device=hidden_states.device
        )

        return sparse_attn_indexer_fake(
            hidden_states,
            k_cache_prefix,
            kv_cache,
            q_quant,
            q_scale,
            k,
            weights,
            quant_block_size,
            scale_fmt,
            topk_tokens,
            head_dim,
            max_model_len,
            total_seq_lens,
            topk_indices_buffer,
            skip_k_cache_insert,
            use_fp4_cache,
        )
    attn_metadata_narrowed = attn_metadata[k_cache_prefix]
    assert isinstance(attn_metadata_narrowed, DeepseekV32IndexerMetadata)
    slot_mapping = attn_metadata_narrowed.slot_mapping
    has_decode = attn_metadata_narrowed.num_decodes > 0
    has_prefill = attn_metadata_narrowed.num_prefills > 0
    num_decode_tokens = attn_metadata_narrowed.num_decode_tokens

    # q_scale is required iff the FP4 cache path is enabled; the FP8 path
    # folds the Q scale into `weights` inside fused_indexer_q_rope_quant.
    if use_fp4_cache:
        assert q_scale is not None, "use_fp4_cache=True requires q_scale"
    else:
        assert q_scale is None, "q_scale must be None when use_fp4_cache=False"

    # During speculative decoding, k may be padded to the CUDA graph batch
    # size while slot_mapping only covers actual tokens. Truncate k to avoid
    # out-of-bounds reads in the kernel.
    num_tokens = slot_mapping.shape[0]
    if k is not None:
        k = k[:num_tokens]

    if not skip_k_cache_insert:
        # scale_fmt can be None, but the function expects str
        assert scale_fmt is not None
        assert not use_fp4_cache, "Unfused FP4 Insert is not supported yet"
        ops.indexer_k_quant_and_cache(
            k,
            kv_cache,
            slot_mapping,
            quant_block_size,
            scale_fmt,
        )

    # The buffer must be pre-filled with -1 (the "no token" sentinel) before the
    # top-k kernels scatter valid indices into it. On the fused deepseek_v32
    # nvidia path, _fused_norm_rope_kernel already cleared the same
    # [:num_tokens, :topk] region earlier in this forward, so skip the redundant
    # fill.
    if not skip_topk_buffer_clear:
        topk_indices_buffer[: hidden_states.shape[0]] = -1
    if has_prefill:
        prefill_metadata = attn_metadata_narrowed.prefill
        assert prefill_metadata is not None

        # Get the full shared workspace buffers once (will allocate on first use).
        # Layout switches between FP8 (head_dim bytes + 4-byte fp32 scale) and
        # MXFP4 (head_dim/2 bytes packed + head_dim/MXFP4_BLOCK_SIZE ue8m0
        # scales) based on use_fp4_cache.
        workspace_manager = current_workspace_manager()
        values_spec, scales_spec = _gather_workspace_shapes(
            total_seq_lens, head_dim, fp8_dtype, use_fp4_cache
        )
        k_quant_full, k_scale_full = workspace_manager.get_simultaneous(
            values_spec,
            scales_spec,
        )
        # TQ_IDXSPLIT: the chunk groups the TP split takes are scored here, this rank its share of their rows;
        # None (always, with the variable unset) = it took none and the loop below is the image's for every chunk
        _tq_idxsplit_done = None
        if _TQ_IDXSPLIT is not None:
            _tq_idxsplit_done = _tq_idxsplit_prefill(
                _TQ_IDXSPLIT,
                k_cache_prefix,
                prefill_metadata,
                kv_cache,
                q_quant,
                q_scale,
                weights,
                k_quant_full,
                k_scale_full,
                topk_indices_buffer,
                topk_tokens,
                use_fp4_cache,
                dcp_world_size,
                dcp_rank=dcp_rank,
                cp_kv_cache_interleave_size=cp_kv_cache_interleave_size,
            )
        for chunk in prefill_metadata.chunks:
            if _tq_idxsplit_done is not None and id(chunk) in _tq_idxsplit_done:
                continue  # TQ_IDXSPLIT: this chunk's rows are in the buffer already
            cu_seqlen_ks = chunk.cu_seqlen_ks
            cu_seqlen_ke = chunk.cu_seqlen_ke
            assert chunk.local_cu_seq_lens is not None
            k_quant = k_quant_full[: chunk.max_local_total_seq_lens]
            k_scale = k_scale_full[: chunk.max_local_total_seq_lens]
            if not chunk.skip_kv_gather and chunk.local_total_seq_lens > 0:
                ops.cp_gather_indexer_k_quant_cache(
                    kv_cache,
                    k_quant,
                    k_scale,
                    chunk.block_table,
                    chunk.local_cu_seq_lens,
                )

            q_slice = q_quant[chunk.token_start : chunk.token_end]
            q_scale_slice = (
                q_scale[chunk.token_start : chunk.token_end]
                if q_scale is not None
                else None
            )
            topk_indices = topk_indices_buffer[
                chunk.token_start : chunk.token_end, :topk_tokens
            ]

            if chunk.local_total_seq_lens == 0:
                logits = q_slice.new_empty((q_slice.shape[0], 0), dtype=torch.float32)
                topk_indices.fill_(-1)
            else:
                # DeepGEMM scalar-type tags (zero-copy): MXFP4 values → int8
                # (kPackedFP4), scales → int32 squeezed to 1-D kv_sf / 2-D q_sf.
                if use_fp4_cache:
                    q_slice_cast = q_slice.view(torch.int8)
                    k_quant_cast = k_quant.view(torch.int8)
                    k_scale_cast = k_scale.view(torch.int32).squeeze(-1)
                else:
                    q_slice_cast = q_slice
                    k_quant_cast = k_quant
                    k_scale_cast = k_scale.view(torch.float32).squeeze(-1)
                if current_platform.is_xpu():
                    if q_scale_slice is not None:
                        raise RuntimeError("XPU fp8_mqa_logits does not support FP4 Q")
                    logits = torch.ops.vllm.xpu_fp8_mqa_logits(
                        q_slice_cast,
                        k_quant_cast,
                        k_scale_cast,
                        weights[chunk.token_start : chunk.token_end],
                        cu_seqlen_ks,
                        cu_seqlen_ke,
                    )
                else:
                    logits = fp8_fp4_mqa_logits(
                        (q_slice_cast, q_scale_slice),
                        (k_quant_cast, k_scale_cast),
                        weights[chunk.token_start : chunk.token_end],
                        cu_seqlen_ks,
                        cu_seqlen_ke,
                        clean_logits=False,
                    )
                num_rows = logits.shape[0]
                ops.top_k_per_row_prefill(
                    logits,
                    cu_seqlen_ks,
                    cu_seqlen_ke,
                    topk_indices,
                    num_rows,
                    logits.stride(0),
                    logits.stride(1),
                    topk_tokens,
                )

            _merge_dcp_topk_global(
                logits,
                topk_indices,
                topk_tokens,
                dcp_rank,
                dcp_world_size,
                cp_kv_cache_interleave_size,
                row_starts=chunk.cu_seqlen_ks,
            )

    if has_decode:
        decode_metadata = attn_metadata_narrowed.decode
        assert decode_metadata is not None
        kv_cache = kv_cache_as_quant_view(kv_cache, head_dim, use_fp4_cache)
        decode_lens = decode_metadata.decode_lens
        if decode_metadata.requires_padding:
            # pad in edge case where we have short chunked prefill length <
            # decode_threshold since we unstrictly split
            # prefill and decode by decode_threshold
            # (currently set to 1 + speculative tokens).
            # FP8 Q is float8_e4m3fn (pack_seq_triton's fp32 pad path is OK —
            # downstream context_lens masks stale slots). MXFP4 Q is two
            # uint8 tensors (values + ue8m0 scales) — use the dedicated uint8
            # packer with pad_byte=0 so padded slots dequantize to 0 and
            # can't produce NaN/Inf in the logits kernel.
            if q_scale is not None:
                padded_q_quant_decode_tokens = pack_seq_triton(
                    q_quant[:num_decode_tokens], decode_lens, pad_value=0
                )
                padded_q_scale = pack_seq_triton(
                    q_scale[:num_decode_tokens], decode_lens, pad_value=0
                )
            else:
                padded_q_quant_decode_tokens = pack_seq_triton(
                    q_quant[:num_decode_tokens], decode_lens
                )
                padded_q_scale = None
        else:
            padded_q_quant_decode_tokens = q_quant[:num_decode_tokens].reshape(
                decode_lens.shape[0], -1, *q_quant.shape[1:]
            )
            if q_scale is not None:
                padded_q_scale = q_scale[:num_decode_tokens].reshape(
                    decode_lens.shape[0], -1, *q_scale.shape[1:]
                )
            else:
                padded_q_scale = None
        # TODO: move and optimize below logic with triton kernels
        batch_size = padded_q_quant_decode_tokens.shape[0]
        next_n = padded_q_quant_decode_tokens.shape[1]
        num_padded_tokens = batch_size * next_n
        seq_lens = decode_metadata.seq_lens[:batch_size]
        # seq_lens is always 2D: (B, next_n) for native spec decode, (B, 1)
        # otherwise. deep_gemm fp8_fp4_paged_mqa_logits requires 2D context_lens;
        # the downstream topk kernels accept both 1D and 2D.
        padded_q_quant_cast = (
            padded_q_quant_decode_tokens.view(torch.int8)
            if use_fp4_cache
            else padded_q_quant_decode_tokens
        )
        if current_platform.is_xpu():
            if padded_q_scale is not None:
                raise RuntimeError("XPU fp8_paged_mqa_logits does not support FP4 Q")
            seq_lens_xpu = (
                seq_lens[:, -1].contiguous() if seq_lens.ndim == 2 else seq_lens
            )
            logits = torch.ops.vllm.xpu_fp8_paged_mqa_logits(
                padded_q_quant_cast,
                kv_cache,
                weights[:num_padded_tokens],
                seq_lens_xpu,
                decode_metadata.block_table,
                decode_metadata.schedule_metadata,
                max_model_len,
            )
        else:
            logits = fp8_fp4_paged_mqa_logits(
                (padded_q_quant_cast, padded_q_scale),
                kv_cache,
                weights[:num_padded_tokens],
                seq_lens,
                decode_metadata.block_table,
                decode_metadata.schedule_metadata,
                max_model_len=max_model_len,
                clean_logits=False,
            )
        num_rows = logits.shape[0]
        topk_indices = topk_indices_buffer[:num_padded_tokens, :topk_tokens]

        use_cooperative_topk = (
            current_platform.is_cuda()
            and topk_tokens in (512, 1024, 2048)
            and num_rows <= 32
            and logits.stride(0) % 4 == 0  # TMA 16-byte alignment
            and current_platform.has_device_capability(90)
            and not current_platform.is_device_capability_family(120)
        )
        use_persistent_topk = current_platform.is_cuda() and topk_tokens in (
            512,
            1024,
            2048,
        )
        if use_cooperative_topk:
            workspace_manager = current_workspace_manager()
            (topk_workspace,) = workspace_manager.get_simultaneous(
                ((RADIX_TOPK_WORKSPACE_SIZE,), torch.uint8),
            )
            torch.ops._C.cooperative_topk(
                logits,
                seq_lens,
                topk_indices,
                topk_workspace,
                topk_tokens,
                attn_metadata_narrowed.max_seq_len,
            )
        elif use_persistent_topk:
            workspace_manager = current_workspace_manager()
            (topk_workspace,) = workspace_manager.get_simultaneous(
                ((RADIX_TOPK_WORKSPACE_SIZE,), torch.uint8),
            )
            torch.ops._C.persistent_topk(
                logits,
                seq_lens,
                topk_indices,
                topk_workspace,
                topk_tokens,
                logits.shape[1],
            )
        else:
            ops.top_k_per_row_decode(
                logits,
                next_n,
                seq_lens,
                topk_indices,
                num_rows,
                logits.stride(0),
                logits.stride(1),
                topk_tokens,
            )

        if decode_metadata.global_seq_lens is not None:
            _merge_dcp_topk_global(
                logits,
                topk_indices,
                topk_tokens,
                dcp_rank,
                dcp_world_size,
                cp_kv_cache_interleave_size,
            )

        if decode_metadata.requires_padding:
            # if padded, we need to unpack
            # the topk indices removing padded tokens
            topk_indices = unpack_seq_triton(
                topk_indices.reshape(batch_size, -1, topk_indices.shape[-1]),
                decode_lens,
            )
            topk_indices_buffer[: topk_indices.shape[0], : topk_indices.shape[-1]] = (
                topk_indices
            )

    return topk_indices_buffer


def sparse_attn_indexer_fake(
    hidden_states: torch.Tensor,
    k_cache_prefix: LayerNameType,
    kv_cache: torch.Tensor,
    q_quant: torch.Tensor,
    q_scale: torch.Tensor | None,
    k: torch.Tensor,
    weights: torch.Tensor,
    quant_block_size: int,
    scale_fmt: str | None,
    topk_tokens: int,
    head_dim: int,
    max_model_len: int,
    total_seq_lens: int,
    topk_indices_buffer: torch.Tensor | None,
    skip_k_cache_insert: bool,
    use_fp4_cache: bool = False,
    dcp_rank: int = 0,
    dcp_world_size: int = 1,
    cp_kv_cache_interleave_size: int = 1,
    skip_topk_buffer_clear: bool = False,
) -> torch.Tensor:
    return topk_indices_buffer


direct_register_custom_op(
    op_name="sparse_attn_indexer",
    op_func=sparse_attn_indexer,
    mutates_args=["topk_indices_buffer"],
    fake_impl=sparse_attn_indexer_fake,
    dispatch_key=current_platform.dispatch_key,
)


@CustomOp.register("sparse_attn_indexer")
class SparseAttnIndexer(CustomOp):
    """Sparse Attention Indexer Custom Op Layer. This layer is extracted as a
    separate custom op since it involves heavy custom kernels like `mqa_logits`,
    `paged_mqa_logits` and `top_k_per_row`, etc. Those kernels maybe requires
    specific memory layout or implementation for different hardware backends to
    achieve optimal performance.

    For now, the default native path will use CUDA backend path. Other platform
    may requires add the corresponding Custom Op name `sparse_attn_indexer` to
    `custom_ops` in `CompilationConfig` to enable the platform specific path.
    """

    def __init__(
        self,
        k_cache,
        quant_block_size: int,
        scale_fmt: str,
        topk_tokens: int,
        head_dim: int,
        max_model_len: int,
        max_total_seq_len: int,
        topk_indices_buffer: torch.Tensor,
        skip_k_cache_insert: bool = False,
        use_fp4_cache: bool = False,
    ):
        super().__init__()
        self.k_cache = k_cache
        self.quant_block_size = quant_block_size
        self.scale_fmt = scale_fmt
        self.topk_tokens = topk_tokens
        self.head_dim = head_dim
        self.max_model_len = max_model_len
        self.max_total_seq_len = max_total_seq_len
        self.topk_indices_buffer = topk_indices_buffer
        self.skip_k_cache_insert = skip_k_cache_insert
        self.use_fp4_cache = use_fp4_cache
        # DCP scalars are constant for the run; resolve them here (config is set
        # during model construction) and pass them into the custom op, rather
        # than threading them through per-step metadata.
        parallel_config = get_current_vllm_config().parallel_config
        self.dcp_world_size = parallel_config.decode_context_parallel_size
        self.dcp_rank = get_dcp_group().rank_in_group if self.dcp_world_size > 1 else 0
        self.cp_kv_cache_interleave_size = parallel_config.cp_kv_cache_interleave_size
        if current_platform.is_cuda() and not has_deep_gemm():
            raise RuntimeError(
                "Sparse Attention Indexer CUDA op requires DeepGEMM support in "
                "the current vLLM environment."
            )
        # TQ_IDXSPLIT: once per worker, whether the TP split is on here (one log line); nothing with the variable unset
        _tq_idxsplit_register(self)

    def forward_native(
        self,
        hidden_states: torch.Tensor,
        q_quant: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        k: torch.Tensor,
        weights: torch.Tensor,
    ):
        if current_platform.is_cuda() or current_platform.is_xpu():
            return self.forward_cuda(hidden_states, q_quant, k, weights)
        elif current_platform.is_rocm():
            return self.forward_hip(hidden_states, q_quant, k, weights)
        else:
            raise NotImplementedError(
                "SparseAttnIndexer native forward is only implemented for "
                "CUDA, ROCm and XPU platforms."
            )

    def forward_cuda(
        self,
        hidden_states: torch.Tensor,
        q_quant: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        k: torch.Tensor,
        weights: torch.Tensor,
    ):
        # FP8 path: single tensor (per-token scale is folded into `weights`).
        # FP4 path: (values, scales) tuple with scales required by the kernel.
        if isinstance(q_quant, tuple):
            q_values, q_scale = q_quant
        else:
            q_values, q_scale = q_quant, None
        return torch.ops.vllm.sparse_attn_indexer(
            hidden_states,
            _encode_layer_name(self.k_cache.prefix),
            self.k_cache.kv_cache,
            q_values,
            q_scale,
            k,
            weights,
            self.quant_block_size,
            self.scale_fmt,
            self.topk_tokens,
            self.head_dim,
            self.max_model_len,
            self.max_total_seq_len,
            self.topk_indices_buffer,
            self.skip_k_cache_insert,
            self.use_fp4_cache,
            self.dcp_rank,
            self.dcp_world_size,
            self.cp_kv_cache_interleave_size,
        )

    def forward_xpu(
        self,
        hidden_states: torch.Tensor,
        q_fp8: torch.Tensor,
        k: torch.Tensor,
        weights: torch.Tensor,
    ):
        return self.forward_cuda(hidden_states, q_fp8, k, weights)

    def forward_hip(
        self,
        hidden_states: torch.Tensor,
        q_quant: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        k: torch.Tensor,
        weights: torch.Tensor,
    ):
        assert not self.use_fp4_cache, "AMD platform doesn't support fp4 cache yet"
        assert isinstance(q_quant, torch.Tensor), (
            "AMD sparse_attn_indexer expects a single FP8 q_quant tensor"
        )
        if rocm_aiter_ops.is_enabled():
            return torch.ops.vllm.rocm_aiter_sparse_attn_indexer(
                hidden_states,
                _encode_layer_name(self.k_cache.prefix),
                self.k_cache.kv_cache,
                q_quant,
                k,
                weights,
                self.quant_block_size,
                self.scale_fmt,
                self.topk_tokens,
                self.head_dim,
                self.max_model_len,
                self.max_total_seq_len,
                self.topk_indices_buffer,
                skip_k_cache_insert=self.skip_k_cache_insert,
            )
        raise RuntimeError(
            "Sparse attention indexer ROCm path is only supported on AITER. "
            "Please enable aiter with VLLM_ROCM_USE_AITER=1"
        )
