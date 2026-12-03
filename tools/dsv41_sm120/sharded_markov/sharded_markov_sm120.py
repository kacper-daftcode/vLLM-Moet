"""vLLM-Moet sm_120:
  - Persistent 1-launch Transposed CUDA C++ TP4 Sharded Markov (VLLM_MOET_SHARDED_MARKOV=1,
    VLLM_MOET_SHARDED_MARKOV_PERSISTENT=1): 100% bit-exact with Triton fused_markov.py (both
    temp==0 and temp>0, fp32 and fp64), skips draft_logits push/scatter on GPU when all active
    requests are greedy.
  - Vocab-Sharded Greedy Target Verify (VLLM_MOET_SHARDED_VERIFY=1): skips target lm_head
    AllGather + 8 RejectionSampler Triton launches on greedy batches (100% bit-exact).
"""
from __future__ import annotations

import logging
import os
from pathlib import Path

import torch

from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.sample.gumbel import gumbel_noised_argmax, spec_step_seed

logger = logging.getLogger("vllm.moet.sharded_markov_sm120")

BLOCK = 256
K_CHUNK = 64
NUM_WARPS = 4
MAX_ROWS = 8
MAX_VERIFY_ROWS = 128
MAX_K = 8
MAX_SHARD = 32768
EXCH_SLOTS = 16
LOGITS_SLOTS = 4
VERIFY_SLOTS = 16

_EXT = None
_STATE: dict | None = None
_DISABLED_REASON: str | None = None
_W2_SHARDS: dict[tuple[int, int, int], torch.Tensor] = {}
_W2_T_SHARDS: dict[tuple[int, int, int], torch.Tensor] = {}


def enabled() -> bool:
    return os.environ.get("VLLM_MOET_SHARDED_MARKOV", "0") == "1"


def persistent_enabled() -> bool:
    return os.environ.get("VLLM_MOET_SHARDED_MARKOV_PERSISTENT", "1") == "1"


def verify_enabled() -> bool:
    return os.environ.get("VLLM_MOET_SHARDED_VERIFY", "0") == "1"


def _build():
    global _EXT
    if _EXT is None:
        from torch.utils.cpp_extension import load

        here = Path(__file__).resolve().parent
        _EXT = load(
            name="vllm_moet_markov_p2p_sm120_v2",
            sources=[str(here / "markov_p2p_sm120.cu")],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_120a,code=sm_120a"],
            verbose=False,
        )
    return _EXT


@triton.jit
def _sharded_markov_step_kernel(
    prev_tok_ptr,
    input_ids_ptr,
    anchor_idx_ptr,
    w1_ptr,
    w2_shard_ptr,
    base_shard_ptr,
    base_stride,
    staging_ptr,
    staging_stride_k,
    staging_stride_r,
    idx_map_ptr,
    idx_stride,
    pos_ptr,
    pos_stride,
    temp_ptr,
    seeds_ptr,
    out_max_ptr,
    out_arg_ptr,
    voff,
    vocab_local,
    nb,
    STEP: tl.constexpr,
    ROWS: tl.constexpr,
    RANK: tl.constexpr,
    BLOCK: tl.constexpr,
    K_CHUNK: tl.constexpr,
    USE_FP64: tl.constexpr,
):
    b = tl.program_id(0)
    vl = b * BLOCK + tl.arange(0, BLOCK)
    vmask = vl < vocab_local
    vg = voff + vl

    for r in tl.static_range(ROWS):
        if STEP == 0:
            prev = tl.load(input_ids_ptr + tl.load(anchor_idx_ptr + r)).to(tl.int64)
        else:
            prev = tl.load(prev_tok_ptr + r).to(tl.int64)

        acc = tl.zeros([BLOCK], dtype=tl.float32)
        for k0 in tl.static_range(0, RANK, K_CHUNK):
            k = k0 + tl.arange(0, K_CHUNK)
            w = tl.load(
                w2_shard_ptr + vl[:, None].to(tl.int64) * RANK + k[None, :],
                mask=vmask[:, None],
                other=0.0,
            ).to(tl.float32)
            e = tl.load(w1_ptr + prev * RANK + k).to(tl.float32)
            acc += tl.sum(w * e[None, :], axis=1)

        bias = acc.to(tl.bfloat16).to(tl.float32)
        base = tl.load(base_shard_ptr + r * base_stride + vl, mask=vmask, other=0.0)
        logits = (base.to(tl.float32) + bias).to(tl.bfloat16)

        req = tl.load(idx_map_ptr + r * idx_stride + STEP).to(tl.int64)
        valid = req >= 0
        tl.store(
            staging_ptr + STEP * staging_stride_k + r * staging_stride_r + vl,
            logits,
            mask=vmask,
        )

        temp = tl.load(temp_ptr + req, mask=valid, other=0.0).to(tl.float32)
        seed = spec_step_seed(tl.load(seeds_ptr + req, mask=valid, other=0), STEP)
        pos = tl.load(pos_ptr + r * pos_stride + STEP) - 1
        lf = tl.where(vmask, logits.to(tl.float32), float("-inf"))
        value, idx = gumbel_noised_argmax(
            lf, vg, vmask, seed, pos, temp,
            IS_DRAFTING=True, USE_FP64=USE_FP64, APPLY_TEMPERATURE=True,
        )
        tl.store(out_max_ptr + r * nb + b, value)
        tl.store(out_arg_ptr + r * nb + b, (voff + b * BLOCK + idx).to(tl.int64))


def _init() -> dict | None:
    global _STATE, _DISABLED_REASON
    if _STATE is not None or _DISABLED_REASON is not None:
        return _STATE
    try:
        import torch.distributed as dist
        from vllm.distributed.parallel_state import get_tp_group

        tp = get_tp_group()
        ws, rank = tp.world_size, tp.rank_in_group
        if ws != 4:
            _DISABLED_REASON = f"tp_size={ws} (needs 4)"
            return None
        if torch.cuda.is_current_stream_capturing():
            return None

        ext = _build()
        dev = torch.cuda.current_device()
        exch_data = ext.alloc_shared(EXCH_SLOTS * 4 * MAX_ROWS * 16)
        exch_flags = ext.alloc_shared(EXCH_SLOTS * 4 * 4)
        logits_data = ext.alloc_shared(LOGITS_SLOTS * 4 * MAX_K * MAX_ROWS * MAX_SHARD * 2)
        logits_flags = ext.alloc_shared(LOGITS_SLOTS * MAX_K * 4 * 4)
        vdata = ext.alloc_shared(VERIFY_SLOTS * 4 * MAX_VERIFY_ROWS * 16)
        vflags = ext.alloc_shared(VERIFY_SLOTS * 4 * 4)

        handles = [None] * ws
        dist.all_gather_object(
            handles,
            (
                ext.ipc_handle(exch_data),
                ext.ipc_handle(exch_flags),
                ext.ipc_handle(logits_data),
                ext.ipc_handle(logits_flags),
                ext.ipc_handle(vdata),
                ext.ipc_handle(vflags),
            ),
            group=tp.cpu_group,
        )
        peers = [r for r in range(ws) if r != rank]
        _STATE = dict(
            ext=ext,
            rank=rank,
            ws=ws,
            dev=dev,
            num_sms=int(torch.cuda.get_device_properties(dev).multi_processor_count),
            exch_data=exch_data,
            exch_flags=exch_flags,
            peers_exch_data=[ext.ipc_open(handles[r][0]) for r in peers],
            peers_exch_flags=[ext.ipc_open(handles[r][1]) for r in peers],
            logits_data=logits_data,
            logits_flags=logits_flags,
            peers_logits_data=[ext.ipc_open(handles[r][2]) for r in peers],
            peers_logits_flags=[ext.ipc_open(handles[r][3]) for r in peers],
            vdata=vdata,
            vflags=vflags,
            peers_vdata=[ext.ipc_open(handles[r][4]) for r in peers],
            peers_vflags=[ext.ipc_open(handles[r][5]) for r in peers],
            exch_ctrl=torch.zeros(4, dtype=torch.int32, device=dev),
            logits_ctrl=torch.zeros(4, dtype=torch.int32, device=dev),
            vctrl=torch.zeros(4, dtype=torch.int32, device=dev),
            block_done=torch.zeros(16, dtype=torch.int32, device=dev),
            step_ready=torch.zeros(1, dtype=torch.int32, device=dev),
            need_logits_push=torch.zeros(1, dtype=torch.int32, device=dev),
            push_done=torch.zeros(LOGITS_SLOTS * MAX_K, dtype=torch.int32, device=dev),
            scatter_done=torch.zeros(1, dtype=torch.int32, device=dev),
            verify_done=torch.zeros(1, dtype=torch.int32, device=dev),
            timeout_cnt=torch.zeros(1, dtype=torch.int32, device=dev),
            prev_tok=torch.empty(MAX_ROWS, dtype=torch.int64, device=dev),
            local_staging=torch.empty((MAX_K, MAX_ROWS, MAX_SHARD), dtype=torch.bfloat16, device=dev),
            local_max_f32=torch.empty((MAX_ROWS, MAX_SHARD // BLOCK), dtype=torch.float32, device=dev),
            local_max_f64=torch.empty((MAX_ROWS, MAX_SHARD // BLOCK), dtype=torch.float64, device=dev),
            local_arg=torch.empty((MAX_ROWS, MAX_SHARD // BLOCK), dtype=torch.int64, device=dev),
            v_block_max=torch.empty((MAX_VERIFY_ROWS, 16), dtype=torch.float32, device=dev),
            v_block_arg=torch.empty((MAX_VERIFY_ROWS, 16), dtype=torch.int64, device=dev),
            side_stream=torch.cuda.Stream(device=dev),
            step_events=[torch.cuda.Event() for _ in range(MAX_K)],
            done_event=torch.cuda.Event(),
        )
        logger.info(
            "vllm-moet sm_120 sharded Markov v2 + sharded verify initialized: rank %d of %d, persistent=%s, verify=%s",
            rank, ws, persistent_enabled(), verify_enabled(),
        )
        return _STATE
    except Exception as exc:
        _STATE = None
        _DISABLED_REASON = repr(exc)
        logger.warning("vllm-moet sm_120 sharded Markov v2 unavailable, falling back: %r", exc)
        return None


def _get_w2_shard(w2: torch.Tensor, voff: int, shard: int) -> torch.Tensor:
    key = (w2.data_ptr(), voff, shard)
    t = _W2_SHARDS.get(key)
    if t is None:
        vocab, rank_dim = w2.shape
        valid = max(0, min(shard, vocab - voff))
        if valid == shard:
            t = w2[voff : voff + shard].contiguous()
        else:
            t = torch.zeros((shard, rank_dim), dtype=w2.dtype, device=w2.device)
            if valid > 0:
                t[:valid].copy_(w2[voff : voff + valid])
        _W2_SHARDS[key] = t
    return t


def _get_w2_t_shard(w2: torch.Tensor, voff: int, shard: int) -> torch.Tensor:
    """Pre-transposed [32, shard, 8] bf16 layout for 100% coalesced uint4 warp loads."""
    key = (w2.data_ptr(), voff, shard)
    t = _W2_T_SHARDS.get(key)
    if t is None:
        w2s = _get_w2_shard(w2, voff, shard)
        t = w2s.view(shard, 32, 8).permute(1, 0, 2).contiguous()
        _W2_T_SHARDS[key] = t
    return t


def sample_sequential_sharded(
    spec, num_reqs: int, head_hidden: torch.Tensor, base_shard_fn, *, force_store_logits: bool = False
) -> bool:
    """TP4 vocab-sharded DSpark Markov sampling. Returns False if not applicable."""
    if not enabled():
        return False
    n_spec = spec.num_speculative_steps
    if not (1 <= num_reqs <= MAX_ROWS and 1 <= n_spec <= MAX_K):
        return False
    model = spec.model
    head = getattr(getattr(model, "model", None), "markov_head", None)
    if head is None or spec.draft_logits is None:
        return False
    if (
        spec.draft_watermarker is not None
        or spec._d2t_scatter_index is not None
        or spec.use_confidence_head
        or spec.acceptance_estimator is not None
    ):
        return False
    w1, w2 = head.markov_w1.weight, head.markov_w2.weight
    if (
        w1.dtype != torch.bfloat16
        or w2.dtype != torch.bfloat16
        or spec.draft_logits.dtype != torch.bfloat16
        or w1.shape[1] != w2.shape[1]
        or not (w1.is_contiguous() and w2.is_contiguous())
        or head.markov_w2.quant_method.__class__.__name__ != "UnquantizedEmbeddingMethod"
    ):
        return False

    st = _init()
    if st is None:
        return False

    num_sample = num_reqs * n_spec
    sample_hidden = head_hidden[spec.sample_indices[:num_sample]]
    base_shard = base_shard_fn(sample_hidden)
    if base_shard is None or base_shard.dtype != torch.bfloat16 or base_shard.stride(-1) != 1:
        return False

    shard = base_shard.shape[-1]
    if shard > MAX_SHARD or (shard % 8) != 0:
        return False

    vocab = spec.draft_logits.shape[-1]
    voff = st["rank"] * shard
    vocab_local = max(0, min(shard, vocab - voff))
    nb = triton.cdiv(vocab_local, BLOCK)
    if nb <= 0 or nb > MAX_SHARD // BLOCK:
        return False

    rank_dim = w1.shape[1]
    base_shard = base_shard.view(num_reqs, n_spec, shard)
    idx_map = spec.sample_idx_mapping[:num_sample].view(num_reqs, n_spec)
    sample_pos = spec.sample_pos[:num_sample].view(num_reqs, n_spec)
    assert idx_map.stride(1) == 1 and sample_pos.stride(1) == 1

    use_fp64 = bool(spec.use_fp64_gumbel)
    local_max = st["local_max_f64"] if use_fp64 else st["local_max_f32"]
    local_arg = st["local_arg"]
    local_staging = st["local_staging"]
    ext = st["ext"]

    # Persistent 1-launch transposed CUDA C++ path (127 CTAs <= num_sms, rank_dim == 256)
    if (
        persistent_enabled()
        and nb <= st["num_sms"]
        and rank_dim == 256
        and spec.input_buffers.input_ids.dtype == torch.int32
        and spec._anchor_idx.dtype in (torch.int32, torch.int64)
        and sample_pos.dtype in (torch.int32, torch.int64)
        and idx_map.dtype == torch.int64
        and spec.temperature.dtype == torch.float32
        and spec.seeds.dtype == torch.int64
    ):
        w2_t = _get_w2_t_shard(w2, voff, shard)
        ext.run_persistent_markov(
            spec.input_buffers.input_ids,
            spec._anchor_idx,
            w1,
            w2_t,
            base_shard,
            local_staging,
            idx_map,
            sample_pos,
            spec.temperature,
            spec.seeds,
            local_max,
            local_arg,
            st["prev_tok"],
            spec.draft_tokens,
            st["block_done"],
            st["step_ready"],
            st["need_logits_push"],
            st["exch_data"],
            st["exch_flags"],
            st["peers_exch_data"],
            st["peers_exch_flags"],
            st["logits_data"],
            st["logits_flags"],
            st["peers_logits_data"],
            st["peers_logits_flags"],
            spec.draft_logits,
            st["exch_ctrl"],
            st["logits_ctrl"],
            st["push_done"],
            st["scatter_done"],
            st["timeout_cnt"],
            num_reqs,
            n_spec,
            voff,
            vocab_local,
            shard,
            vocab,
            st["rank"],
            use_fp64,
            force_store_logits,
        )
        return True

    # Legacy Triton per-step fallback
    w2_shard = _get_w2_shard(w2, voff, shard)
    main_stream = torch.cuda.current_stream()
    side_stream = st["side_stream"]
    for step in range(n_spec):
        _sharded_markov_step_kernel[(nb,)](
            st["prev_tok"], spec.input_buffers.input_ids, spec._anchor_idx, w1, w2_shard,
            base_shard[:, step], base_shard.stride(0), local_staging,
            local_staging.stride(0), local_staging.stride(1),
            idx_map, idx_map.stride(0), sample_pos, sample_pos.stride(0),
            spec.temperature, spec.seeds, local_max, local_arg,
            voff, vocab_local, nb,
            STEP=step, ROWS=num_reqs, RANK=rank_dim, BLOCK=BLOCK, K_CHUNK=K_CHUNK,
            USE_FP64=use_fp64, num_warps=NUM_WARPS,
        )
        ext.reduce_exchange(
            local_max, local_arg, st["prev_tok"], spec.draft_tokens,
            step, num_reqs, nb, st["rank"], use_fp64,
            st["exch_data"], st["exch_flags"], st["peers_exch_data"], st["peers_exch_flags"],
            st["exch_ctrl"], st["timeout_cnt"],
        )
        # Push step's 64 KB AFTER reduce_exchange so it overlaps with next step's compute (zero PCIe collision!)
        ev = st["step_events"][step]
        ev.record(main_stream)
        with torch.cuda.stream(side_stream):
            side_stream.wait_event(ev)
            ext.push_logits_step(
                local_staging, st["peers_logits_data"], st["peers_logits_flags"],
                st["logits_ctrl"], st["push_done"], st["rank"], step, num_reqs, shard,
            )

    st["done_event"].record(side_stream)
    main_stream.wait_event(st["done_event"])
    ext.scatter_logits(
        local_staging, st["logits_data"], st["logits_flags"], spec.draft_logits, idx_map,
        st["logits_ctrl"], st["scatter_done"], st["timeout_cnt"],
        st["rank"], num_reqs, n_spec, shard, vocab,
    )
    return True


def sharded_greedy_verify(
    local_logits: torch.Tensor,
    input_batch,
    rejection_sampler,
    vocab_size: int,
):
    """TP4 vocab-sharded greedy rejection verification (100% bit-exact with RejectionSampler).

    Returns SamplerOutput or None (caller falls back to standard AllGather + RejectionSampler).
    """
    if not verify_enabled():
        return None
    st = _init()
    if st is None:
        return None
    if (
        local_logits.dim() != 2
        or local_logits.dtype != torch.bfloat16
        or local_logits.stride(-1) != 1
        or (local_logits.stride(0) % 8) != 0
        or (local_logits.data_ptr() % 16) != 0
        or not local_logits.is_cuda
    ):
        return None
    num_logits, shard = local_logits.shape
    num_reqs = input_batch.num_reqs
    if num_reqs <= 0 or num_logits <= 0 or num_logits > MAX_VERIFY_ROWS or num_reqs > MAX_VERIFY_ROWS:
        return None
    if shard > MAX_SHARD or (shard % 8) != 0:
        return None
    if not (
        input_batch.input_ids.dtype == torch.int32 and input_batch.input_ids.is_contiguous()
        and input_batch.positions.dtype in (torch.int32, torch.int64) and input_batch.positions.is_contiguous()
        and input_batch.logits_indices.dtype == torch.int64 and input_batch.logits_indices.is_contiguous()
        and input_batch.cu_num_logits.dtype == torch.int32 and input_batch.cu_num_logits.is_contiguous()
        and input_batch.idx_mapping.dtype in (torch.int32, torch.int64) and input_batch.idx_mapping.is_contiguous()
        and input_batch.expanded_idx_mapping.dtype in (torch.int32, torch.int64) and input_batch.expanded_idx_mapping.is_contiguous()
        and input_batch.expanded_local_pos.dtype == torch.int32 and input_batch.expanded_local_pos.is_contiguous()
        and input_batch.seq_lens.dtype == torch.int32 and input_batch.seq_lens.is_contiguous()
    ):
        return None
    voff = st["rank"] * shard
    vocab_local = max(0, min(shard, vocab_size - voff))
    if vocab_local <= 0:
        return None

    dev = local_logits.device
    n_spec = rejection_sampler.num_speculative_steps
    sampled = torch.empty((num_reqs, n_spec + 1), dtype=torch.int32, device=dev)
    num_sampled = torch.empty((num_reqs,), dtype=torch.int32, device=dev)
    num_rejected = torch.empty((num_reqs,), dtype=torch.int32, device=dev)

    st["ext"].sharded_greedy_verify(
        local_logits,
        input_batch.input_ids,
        input_batch.positions,
        input_batch.logits_indices,
        input_batch.cu_num_logits,
        input_batch.idx_mapping,
        input_batch.expanded_idx_mapping,
        input_batch.expanded_local_pos,
        input_batch.seq_lens,
        rejection_sampler.sampler.req_states.prefill_len.gpu,
        st["v_block_max"],
        st["v_block_arg"],
        st["verify_done"],
        st["vdata"],
        st["vflags"],
        st["peers_vdata"],
        st["peers_vflags"],
        st["vctrl"],
        st["timeout_cnt"],
        sampled,
        num_sampled,
        num_rejected,
        num_reqs,
        num_logits,
        voff,
        vocab_local,
        st["rank"],
    )
    from vllm.v1.worker.gpu.sample.output import SamplerOutput

    return SamplerOutput(
        sampled_token_ids=sampled,
        num_sampled=num_sampled,
        num_rejected=num_rejected,
        logprobs_tensors=None,
        num_nans=None,
        sampling_mask_tensors=None,
    )
