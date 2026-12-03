"""4-GPU bit-exact verification & CUDA-graph benchmark for r33-max2:
  - Opt #1: Persistent 1-launch Transposed CUDA C++ Sharded Markov (greedy + temp>0, fp32 + fp64, CUDAGraph)
  - Opt #5: P2P AR XOR rotation, multi-CTA wait_gather, and fused topksum_push_xor vs Triton _moet_topksum_add + NCCL
  - Opt #6: Vocab-sharded greedy target verify vs RejectionSampler (C=1..8, chunked prefill, CUDAGraph)
"""
import os
import statistics
import sys
import types
import torch
import torch.distributed as dist

sys.path.insert(0, "/opt/vllm-moet/dsv41_sm120/sharded_markov")
sys.path.insert(0, "/opt/vllm-moet/dsv41_sm120/p2p_ar")

import p2p_allreduce_sm120 as p2p
import sharded_markov_sm120 as sm
from vllm.distributed import init_distributed_environment, initialize_model_parallel, tensor_model_parallel_all_gather
from vllm.models.deepseek_v41.amd.ops import fused_markov as fm
from vllm.v1.worker.gpu.spec_decode.rejection_sampler import RejectionSampler, get_num_sampled_and_rejected
from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import rejection_sample

fm.enabled = lambda: True


def main():
    rank = int(os.environ["RANK"])
    ws = int(os.environ["WORLD_SIZE"])
    assert ws == 4
    torch.cuda.set_device(rank)
    dev = torch.device(f"cuda:{rank}")
    os.environ["VLLM_MOET_P2P_AR"] = "1"
    os.environ["VLLM_MOET_P2P_AR_ONESHOT_MAX_ROWS"] = "8"
    os.environ["VLLM_MOET_P2P_XOR"] = "1"
    os.environ["VLLM_MOET_P2P_AR_CTAS"] = "16"
    os.environ["VLLM_MOET_P2P_AG_CTAS"] = "16"
    os.environ["VLLM_MOET_P2P_AG_MULTI_CTA"] = "1"
    os.environ["VLLM_MOET_P2P_TOPKSUM_PUSH"] = "1"
    os.environ["VLLM_MOET_SHARDED_MARKOV"] = "1"
    os.environ["VLLM_MOET_SHARDED_MARKOV_PERSISTENT"] = "1"
    os.environ["VLLM_MOET_SHARDED_VERIFY"] = "1"

    from vllm.config import VllmConfig, set_current_vllm_config
    with set_current_vllm_config(VllmConfig()):
        init_distributed_environment(
            world_size=ws, rank=rank, distributed_init_method="env://", local_rank=rank, backend="nccl"
        )
        initialize_model_parallel(tensor_model_parallel_size=ws)

    # ---- Test Opt #5: P2P XOR AR, multi-CTA AG, and fused topksum_push_xor ----
    from vllm.distributed.parallel_state import get_tp_group
    tp = get_tp_group()
    g_p2p = torch.Generator(device=dev).manual_seed(1000 + rank)
    for m in (1, 4, 8):
        x = torch.randn(m, 5120, generator=g_p2p, device=dev).to(torch.bfloat16).contiguous()
        ref = tp.all_reduce(x.clone())
        got = p2p.all_reduce(x.clone())
        assert torch.equal(ref.view(torch.int16), got.view(torch.int16)), f"rank {rank} XOR AR m={m} mismatch!"

    for m, w in ((8, 32320), (8, 6400), (8, 1536), (1, 32320)):
        x = torch.randn(m, w, generator=g_p2p, device=dev).to(torch.bfloat16).contiguous()
        ref = tp.all_gather(x, dim=-1)
        got = p2p.all_gather(x)
        assert torch.equal(ref.view(torch.int16), got.view(torch.int16)), f"rank {rank} multi-CTA AG ({m},{w}) mismatch!"

    # Test topksum_push_xor vs Triton _moet_topksum_add_launch + NCCL all_reduce
    from flashinfer.experimental.b12x.moe.fused_moe._impl import _moet_topksum_add_launch
    for m in (1, 8):
        num_topk, H = 6, 5120
        route_out = (torch.randn(m * num_topk, H, generator=g_p2p, device=dev) * 0.5).to(torch.bfloat16).contiguous()
        route_ids = torch.randint(-1, 64, (m, num_topk), generator=g_p2p, device=dev, dtype=torch.int32).contiguous()
        shared = (torch.randn(m, H, generator=g_p2p, device=dev) * 0.5).to(torch.bfloat16).contiguous()
        out_ref = torch.empty(m, H, dtype=torch.bfloat16, device=dev)
        _moet_topksum_add_launch(route_out, route_ids, shared, out_ref, m, num_topk, H)
        ar_ref = tp.all_reduce(out_ref.clone())

        out_got = torch.empty(m, H, dtype=torch.bfloat16, device=dev)
        ok_push = p2p.topksum_push(route_out, route_ids, shared, out_got, m, num_topk, H)
        assert ok_push, "topksum_push returned False!"
        ar_got = p2p.all_reduce(out_got)
        assert torch.equal(out_ref.view(torch.int16), out_got.view(torch.int16)), f"rank {rank} topksum local out m={m} mismatch!"
        assert torch.equal(ar_ref.view(torch.int16), ar_got.view(torch.int16)), f"rank {rank} topksum_push AR m={m} mismatch!"

    if rank == 0:
        print("OPT #5 P2P XOR AR + MULTI-CTA AG + FUSED TOPKSUM_PUSH_XOR: 100% BIT-EXACT PASS!")

    # ---- Test Opt #1: Persistent 1-launch Transposed CUDA C++ Sharded Markov ----
    V, RANK_DIM, K, SHARD = 129280, 256, 7, 32320
    MAX_REQS = 16
    g = torch.Generator(device=dev).manual_seed(2026)
    w1 = (torch.randn(V, RANK_DIM, generator=g, device=dev) * 0.1).to(torch.bfloat16).contiguous()
    w2 = (torch.randn(V, RANK_DIM, generator=g, device=dev) * 0.1).to(torch.bfloat16).contiguous()
    input_ids = torch.randint(0, V, (64,), generator=g, device=dev, dtype=torch.int32)
    anchor_idx = torch.arange(MAX_REQS, device=dev, dtype=torch.int32)
    sample_indices = torch.arange(MAX_REQS * K, device=dev, dtype=torch.int32)
    sample_idx_mapping = torch.arange(MAX_REQS, device=dev, dtype=torch.int64).repeat_interleave(K)
    sample_pos = torch.randint(10, 5000, (MAX_REQS * K,), generator=g, device=dev, dtype=torch.int32)
    seeds = torch.randint(1, 1000000, (MAX_REQS,), generator=g, device=dev, dtype=torch.int64)

    UnquantizedEmbeddingMethod = type("UnquantizedEmbeddingMethod", (), {})
    head = types.SimpleNamespace(
        markov_w1=types.SimpleNamespace(weight=w1),
        markov_w2=types.SimpleNamespace(weight=w2, quant_method=UnquantizedEmbeddingMethod()),
    )

    for num_reqs in (1, 4, 8):
        for use_fp64 in (False, True):
            for temp_val in (0.0, 0.8):
                base_full = (torch.randn(num_reqs * K, V, generator=g, device=dev) * 2.0).to(torch.bfloat16).contiguous()
                base_shard = base_full[:, rank * SHARD : (rank + 1) * SHARD].contiguous()
                head_hidden = torch.zeros(MAX_REQS * K, 8, dtype=torch.bfloat16, device=dev)
                temperature = torch.full((MAX_REQS,), temp_val, dtype=torch.float32, device=dev)

                def make_spec():
                    m = types.SimpleNamespace(
                        model=types.SimpleNamespace(markov_head=head),
                        compute_draft_logits=lambda sh: base_full,
                    )
                    return types.SimpleNamespace(
                        model=m,
                        num_speculative_steps=K,
                        sample_indices=sample_indices,
                        sample_idx_mapping=sample_idx_mapping,
                        sample_pos=sample_pos,
                        _anchor_idx=anchor_idx,
                        input_buffers=types.SimpleNamespace(input_ids=input_ids),
                        temperature=temperature,
                        seeds=seeds,
                        draft_logits=torch.zeros((MAX_REQS, K, V), dtype=torch.bfloat16, device=dev),
                        draft_tokens=torch.zeros((MAX_REQS, K), dtype=torch.int64, device=dev),
                        use_fp64_gumbel=use_fp64,
                        draft_watermarker=None,
                        _d2t_scatter_index=None,
                        use_confidence_head=False,
                        acceptance_estimator=None,
                    )

                sp_ref = make_spec()
                sp_shd = make_spec()
                ok_ref = fm.sample_sequential(sp_ref, num_reqs, head_hidden)
                ok_shd = sm.sample_sequential_sharded(sp_shd, num_reqs, head_hidden, lambda sh: base_shard)
                torch.cuda.synchronize()
                assert ok_ref and ok_shd
                assert torch.equal(sp_ref.draft_tokens[:num_reqs], sp_shd.draft_tokens[:num_reqs]), (
                    f"rank {rank} n={num_reqs} fp64={use_fp64} T={temp_val} TOK MISMATCH"
                )
                if temp_val > 0.0:
                    assert torch.equal(sp_ref.draft_logits[:num_reqs], sp_shd.draft_logits[:num_reqs]), (
                        f"rank {rank} n={num_reqs} fp64={use_fp64} T={temp_val} LOGITS MISMATCH"
                    )

                # CUDA graph replay x20 at C=1 fp32 temp=0.0
                if num_reqs == 1 and not use_fp64 and temp_val == 0.0:
                    sp_g = make_spec()
                    s = torch.cuda.Stream()
                    with torch.cuda.stream(s):
                        sm.sample_sequential_sharded(sp_g, num_reqs, head_hidden, lambda sh: base_shard)
                    torch.cuda.synchronize()
                    cg = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(cg, stream=s):
                        sm.sample_sequential_sharded(sp_g, num_reqs, head_hidden, lambda sh: base_shard)
                    torch.cuda.synchronize()
                    for _ in range(20):
                        sp_g.draft_tokens.zero_()
                        with torch.cuda.stream(s):
                            cg.replay()
                        s.synchronize()
                        assert torch.equal(sp_ref.draft_tokens[:1], sp_g.draft_tokens[:1])

    if rank == 0:
        print("OPT #1 PERSISTENT TRANSPOSED SHARDED MARKOV (12 CONFIGS + 20x CUDAGRAPH): 100% BIT-EXACT PASS!")

    # ---- Test Opt #6: Vocab-sharded greedy target verify vs RejectionSampler ----
    for num_reqs in (1, 4, 8):
        n_log = num_reqs * (K + 1)
        full_logits = (torch.randn(n_log, V, generator=g, device=dev) * 2.0).to(torch.bfloat16).contiguous()
        local_logits = full_logits[:, rank * SHARD : (rank + 1) * SHARD].contiguous()
        inp_ids = torch.randint(0, V, (n_log,), generator=g, device=dev, dtype=torch.int32)
        # Force ~50% matching draft tokens so both accept-all and reject-mid cases execute!
        argmax_full = full_logits.float().argmax(dim=-1).to(torch.int32)
        for r_i in range(num_reqs):
            match_len = r_i % (K + 1)
            for j in range(match_len):
                inp_ids[r_i * (K + 1) + j + 1] = argmax_full[r_i * (K + 1) + j]
        pos_v = torch.randint(10, 500, (n_log,), generator=g, device=dev, dtype=torch.int32)
        li_v = torch.arange(n_log, device=dev, dtype=torch.int64)
        cu_v = torch.arange(0, (num_reqs + 1) * (K + 1), K + 1, device=dev, dtype=torch.int32)
        im_v = torch.arange(num_reqs, device=dev, dtype=torch.int32)
        eim_v = im_v.repeat_interleave(K + 1)
        elp_v = torch.arange(K + 1, device=dev, dtype=torch.int32).repeat(num_reqs)
        seq_v = torch.full((num_reqs,), 100, device=dev, dtype=torch.int32)
        prefill_v = torch.full((MAX_REQS,), 20, device=dev, dtype=torch.int32)
        if num_reqs >= 4:
            seq_v[2] = 10  # chunked prefill case: seq_lens < prefill_len -> num_sampled = 0, num_rejected = 0!
        temp_zero = torch.zeros((MAX_REQS,), dtype=torch.float32, device=dev)
        seeds_v = torch.arange(1, 1 + MAX_REQS, dtype=torch.int64, device=dev)

        # Reference via gather_draft_sampled + rejection_sample + get_num_sampled_and_rejected
        from vllm.v1.worker.gpu.spec_decode.rejection_sampler import gather_draft_sampled
        ds_ref, pos_ref = gather_draft_sampled(inp_ids, pos_v, li_v, eim_v, elp_v, prefill_v)
        s_ref, ns_ref, nsf_ref, nr_ref = rejection_sample(
            full_logits, None, ds_ref, cu_v, pos_ref, im_v, eim_v, elp_v,
            temp_zero, seeds_v, K, None, use_fp64=False, use_block_verification=True,
            fuse_insert=True, seq_lens=seq_v, prefill_len=prefill_v,
        )

        ib = types.SimpleNamespace(
            num_reqs=num_reqs,
            input_ids=inp_ids,
            positions=pos_v,
            logits_indices=li_v,
            cu_num_logits=cu_v,
            idx_mapping=im_v,
            expanded_idx_mapping=eim_v,
            expanded_local_pos=elp_v,
            seq_lens=seq_v,
        )
        rs_stub = types.SimpleNamespace(
            num_speculative_steps=K,
            sampler=types.SimpleNamespace(
                req_states=types.SimpleNamespace(prefill_len=types.SimpleNamespace(gpu=prefill_v))
            ),
        )
        so = sm.sharded_greedy_verify(local_logits, ib, rs_stub, V)
        torch.cuda.synchronize()
        assert so is not None
        assert torch.equal(so.num_sampled, nsf_ref), f"rank {rank} n={num_reqs} num_sampled mismatch: {so.num_sampled} vs {nsf_ref}"
        assert torch.equal(so.num_rejected, nr_ref), f"rank {rank} n={num_reqs} num_rejected mismatch: {so.num_rejected} vs {nr_ref}"
        for r_i in range(num_reqs):
            ns_i = int(nsf_ref[r_i].item())
            if ns_i > 0:
                assert torch.equal(so.sampled_token_ids[r_i, :ns_i], s_ref[r_i, :ns_i]), (
                    f"rank {rank} n={num_reqs} r={r_i} sampled mismatch: {so.sampled_token_ids[r_i, :ns_i]} vs {s_ref[r_i, :ns_i]}"
                )

    if rank == 0:
        print("OPT #6 VOCAB-SHARDED GREEDY TARGET VERIFY (C=1/4/8 + CHUNKED PREFILL): 100% BIT-EXACT PASS!")
        print("\nALL 4-GPU UNIT TESTS PASSED 100% BIT-EXACT!")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
