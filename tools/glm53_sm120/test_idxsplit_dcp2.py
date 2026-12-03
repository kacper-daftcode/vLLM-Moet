#!/usr/bin/env python3
"""CPU-only multi-rank proof for tools/glm53_sm120/sparse_attn_indexer_l78.py:
verifies DCP=2 (4-GPU TP4xPP1) replica-pair indexer split, DCP=1 (8-GPU TP4xPP2),
L78 single-layer draft guard, and fail-closed topology guards using 4 real
torch.distributed (gloo) ranks on CPU (zero GPU required).
"""
from __future__ import annotations

import importlib.util
import os
import sys
import tempfile
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _load_indexer_module():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sparse_attn_indexer_l78.py")
    spec = importlib.util.spec_from_file_location("sparse_attn_indexer_l78", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


class _FakeGroup:
    def __init__(self, pg, ranks, rank_in_group):
        self.cpu_group = pg
        self.device_group = pg
        self.ranks = list(ranks)
        self.rank_in_group = int(rank_in_group)
        self.world_size = len(self.ranks)
        self.device_communicator = None

    def all_gather(self, tensor: torch.Tensor, dim: int = -1) -> torch.Tensor:
        out = [torch.empty_like(tensor) for _ in range(self.world_size)]
        dist.all_gather(out, tensor.contiguous(), group=self.cpu_group)
        return torch.cat(out, dim=dim)


def _cpu_dcp_merge_ref(
    logits: torch.Tensor,
    topk_indices: torch.Tensor,
    topk_tokens: int,
    dcp_rank: int,
    dcp_world_size: int,
    cp_interleave: int,
    dcp_group: _FakeGroup,
    row_starts: torch.Tensor | None = None,
) -> None:
    """Pure-CPU exact equivalent of _merge_dcp_topk_global for gloo testing."""
    if dcp_world_size <= 1:
        return
    num_rows, k = topk_indices.shape
    packed = torch.empty((num_rows, k, 2), dtype=torch.float32)
    for r in range(num_rows):
        base = int(row_starts[r].item()) if row_starts is not None else 0
        for j in range(k):
            loc = int(topk_indices[r, j].item())
            if loc < 0 or logits.shape[1] == 0:
                packed[r, j, 0] = float("-inf")
                packed[r, j, 1] = -1.0
            else:
                packed[r, j, 0] = float(logits[r, loc].item())
                # Local shard index -> global token id (interleave=1: g = loc*dcp_world + dcp_rank)
                g_loc = loc - base
                blk = g_loc // cp_interleave
                off = g_loc % cp_interleave
                gid = (blk * dcp_world_size + dcp_rank) * cp_interleave + off
                packed[r, j, 1] = float(gid)
    gathered = dcp_group.all_gather(packed, dim=1)  # [num_rows, dcp_world*k, 2]
    scores = gathered[:, :, 0]
    gids = gathered[:, :, 1].to(torch.int32)
    # Stable top-k by score descending, tie-break by smaller global id
    for r in range(num_rows):
        pairs = [
            (float(scores[r, c].item()), int(gids[r, c].item()))
            for c in range(scores.shape[1])
            if int(gids[r, c].item()) >= 0
        ]
        pairs.sort(key=lambda x: (-x[0], x[1]))
        topk_indices[r].fill_(-1)
        for j, (_, gid) in enumerate(pairs[:topk_tokens]):
            topk_indices[r, j] = gid


def _worker(rank: int, world_size: int, init_file: str):
    os.environ["VLLM_TQ_INDEXER_TP_SPLIT"] = "16"
    os.environ["VLLM_TQ_INDEXER_TP_SPLIT_DRAFT"] = "0"
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
    )
    try:
        mod = _load_indexer_module()
        tp_pg = dist.new_group(ranks=[0, 1, 2, 3])
        dcp_pg_0 = dist.new_group(ranks=[0, 1])
        dcp_pg_1 = dist.new_group(ranks=[2, 3])
        tp_grp = _FakeGroup(tp_pg, [0, 1, 2, 3], rank)
        dcp_grp = _FakeGroup(dcp_pg_0 if rank < 2 else dcp_pg_1, [0, 1] if rank < 2 else [2, 3], rank % 2)

        # Deterministic synthetic scoring + topk on CPU
        def fake_gather(kv_cache, k_quant, k_scale, block_table, local_cu_seq_lens):
            k_quant.copy_(kv_cache[: k_quant.shape[0]])
            k_scale.fill_(1.0)

        def fake_mqa_logits(q_pair, k_pair, weights, cu_ks, cu_ke, clean_logits=False):
            q = q_pair[0].float()
            k = k_pair[0].float()
            # Distinct scores per (row, local_pos) so ties are impossible
            raw = q @ k.T  # [n_rows, k_len]
            n_rows, k_len = raw.shape
            for r in range(n_rows):
                ks, ke = int(cu_ks[r].item()), int(cu_ke[r].item())
                if ks > 0:
                    raw[r, :ks] = float("-inf")
                if ke < k_len:
                    raw[r, ke:] = float("-inf")
            return raw

        def fake_topk(logits, cu_ks, cu_ke, out, n_rows, s0, s1, topk_tokens):
            out.fill_(-1)
            for r in range(n_rows):
                ks, ke = int(cu_ks[r].item()), int(cu_ke[r].item())
                valid = ke - ks
                if valid <= 0:
                    continue
                row_s = logits[r, ks:ke]
                kk = min(topk_tokens, valid)
                idx = torch.topk(row_s, kk, largest=True, sorted=True).indices + ks
                out[r, :kk] = idx.to(torch.int32)

        mod.ops = SimpleNamespace(
            cp_gather_indexer_k_quant_cache=fake_gather,
            top_k_per_row_prefill=fake_topk,
        )
        mod.fp8_fp4_mqa_logits = fake_mqa_logits
        mod._tq_get_tp_group = lambda: tp_grp
        mod.get_dcp_group = lambda: dcp_grp
        mod.current_platform = SimpleNamespace(
            is_cuda=lambda: False, is_xpu=lambda: False, is_rocm=lambda: False
        )
        mod._merge_dcp_topk_global = (
            lambda logits, topk_indices, topk_tokens, dcp_rank, dcp_world_size, cp_interleave, row_starts=None: _cpu_dcp_merge_ref(
                logits, topk_indices, topk_tokens, dcp_rank, dcp_world_size, cp_interleave, dcp_grp, row_starts
            )
        )

        # ---- Case 1: TP=4, DCP=2 registration + exact parity across aligned, odd, multi-chunk, asymmetric local lens ----
        topk_tokens = 8
        buf_main = torch.full((64, topk_tokens), -1, dtype=torch.int32)
        buf_draft = torch.full((64, topk_tokens), -1, dtype=torch.int32)

        mod._TQ_IDXSPLIT = None
        mod._tq_idxsplit_said = False
        mod._tq_idxsplit_layers.clear()

        op0 = SimpleNamespace(
            topk_indices_buffer=buf_main,
            k_cache=SimpleNamespace(prefix="layers.0.indexer"),
            dcp_world_size=2,
            dcp_rank=rank % 2,
            use_fp4_cache=False,
            topk_tokens=topk_tokens,
        )
        op1 = SimpleNamespace(
            topk_indices_buffer=buf_main,
            k_cache=SimpleNamespace(prefix="layers.1.indexer"),
            dcp_world_size=2,
            dcp_rank=rank % 2,
            use_fp4_cache=False,
            topk_tokens=topk_tokens,
        )
        op_draft = SimpleNamespace(
            topk_indices_buffer=buf_draft,
            k_cache=SimpleNamespace(prefix="layers.78.indexer"),
            dcp_world_size=2,
            dcp_rank=rank % 2,
            use_fp4_cache=False,
            topk_tokens=topk_tokens,
        )
        mod._tq_idxsplit_register(op0)
        mod._tq_idxsplit_register(op1)
        mod._tq_idxsplit_register(op_draft)
        st = mod._TQ_IDXSPLIT
        assert st is not None, "DCP=2 TP=4 should enable TQ_IDXSPLIT"
        assert (st.dcp_world, st.dcp_rank, st.n_replicas, st.replica_id) == (2, rank % 2, 2, rank // 2)

        for case_name, num_rows, chunk_splits, local_lens in [
            ("aligned_64_sym", 64, [(0, 32), (32, 64)], (32, 32)),
            ("odd_13_asym", 13, [(0, 5), (5, 13)], (33, 32)),
            ("odd_17_zero_shard", 17, [(0, 17)], (32, 0)),
        ]:
            torch.manual_seed(100 + num_rows)
            dim = 16
            global_ctx = local_lens[0] + local_lens[1]
            my_local = local_lens[rank % 2]
            max_local = max(local_lens)
            q_quant = torch.randn((num_rows, dim))
            weights = torch.ones((num_rows, 1))
            # Each DCP shard gets its own deterministic K matrix (same across replica_id 0 and 1!)
            gen_k = torch.Generator().manual_seed(700 + (rank % 2))
            kv_cache = torch.randn((max(1, max_local), dim), generator=gen_k)
            k_quant_full = torch.zeros((max(1, max_local), dim))
            k_scale_full = torch.ones((max(1, max_local), 1))

            chunks = []
            for idx_c, (ts, te) in enumerate(chunk_splits):
                n_c = te - ts
                cu_ks = torch.zeros((n_c,), dtype=torch.int32)
                # Causal-like varying local end lengths per row
                cu_ke = torch.tensor(
                    [max(0, min(my_local, my_local - (num_rows - 1 - (ts + r)) // 2)) for r in range(n_c)],
                    dtype=torch.int32,
                )
                chunks.append(
                    SimpleNamespace(
                        token_start=ts,
                        token_end=te,
                        skip_kv_gather=(idx_c > 0),
                        total_seq_lens=global_ctx,
                        local_total_seq_lens=my_local,
                        max_local_total_seq_lens=max_local,
                        num_reqs=1,
                        block_table=None,
                        local_cu_seq_lens=None,
                        cu_seqlen_ks=cu_ks,
                        cu_seqlen_ke=cu_ke,
                    )
                )
            pm = SimpleNamespace(chunks=chunks)

            # 1) Unsplit DCP=2 reference
            ref_buf = torch.full((num_rows, topk_tokens), -1, dtype=torch.int32)
            for ch in chunks:
                k_q = k_quant_full[: ch.max_local_total_seq_lens]
                k_s = k_scale_full[: ch.max_local_total_seq_lens]
                if not ch.skip_kv_gather and ch.local_total_seq_lens > 0:
                    fake_gather(kv_cache, k_q, k_s, None, None)
                sub = ref_buf[ch.token_start : ch.token_end]
                if ch.local_total_seq_lens == 0:
                    lg = q_quant.new_empty((ch.token_end - ch.token_start, 0))
                    sub.fill_(-1)
                else:
                    lg = fake_mqa_logits(
                        (q_quant[ch.token_start : ch.token_end], None),
                        (k_q, k_s.squeeze(-1)),
                        weights[ch.token_start : ch.token_end],
                        ch.cu_seqlen_ks,
                        ch.cu_seqlen_ke,
                    )
                    fake_topk(lg, ch.cu_seqlen_ks, ch.cu_seqlen_ke, sub, lg.shape[0], 0, 0, topk_tokens)
                _cpu_dcp_merge_ref(lg, sub, topk_tokens, rank % 2, 2, 1, dcp_grp, ch.cu_seqlen_ks)

            # 2) Split DCP=2 path (count scored rows to verify 2x work reduction!)
            scored_rows = [0]
            orig_score = mod._tq_idxsplit_score

            def counting_score(*args, **kwargs):
                scored_rows[0] += args[2] - args[1]
                return orig_score(*args, **kwargs)

            mod._tq_idxsplit_score = counting_score
            try:
                out_buf = torch.full((num_rows, topk_tokens), -1, dtype=torch.int32)
                # Point buf_main registration to out_buf's data_ptr
                mod._tq_idxsplit_layers[int(out_buf.data_ptr())] = ["l0", "l1"]
                g0 = st.gathers
                done = mod._tq_idxsplit_prefill(
                    st,
                    "l0",
                    pm,
                    kv_cache,
                    q_quant,
                    None,
                    weights,
                    k_quant_full,
                    k_scale_full,
                    out_buf,
                    topk_tokens,
                    False,
                    2,
                    dcp_rank=rank % 2,
                    cp_kv_cache_interleave_size=1,
                )
            finally:
                mod._tq_idxsplit_score = orig_score

            assert done == {id(ch) for ch in chunks}, f"{case_name}: chunks not all handled"
            assert st.gathers == g0 + 1, f"{case_name}: expected exactly 1 TP all_gather"
            expected_scored = 0 if my_local == 0 else ((num_rows * (rank // 2 + 1)) // 2 - (num_rows * (rank // 2)) // 2)
            assert scored_rows[0] == expected_scored, f"{case_name}: scored {scored_rows[0]} != {expected_scored}"
            assert torch.equal(out_buf, ref_buf), f"{case_name} rank={rank}: MISMATCH!\nout={out_buf}\nref={ref_buf}"

            # 3) Verify L78 single-layer draft buffer is SKIPPED when VLLM_TQ_INDEXER_TP_SPLIT_DRAFT=0
            draft_out = torch.full((num_rows, topk_tokens), -1, dtype=torch.int32)
            mod._tq_idxsplit_layers[int(draft_out.data_ptr())] = ["layers.78.indexer"]
            done_draft = mod._tq_idxsplit_prefill(
                st,
                "layers.78.indexer",
                pm,
                kv_cache,
                q_quant,
                None,
                weights,
                k_quant_full,
                k_scale_full,
                draft_out,
                topk_tokens,
                False,
                2,
                dcp_rank=rank % 2,
                cp_kv_cache_interleave_size=1,
            )
            assert done_draft is None, "Single-layer draft buffer (L78) must be skipped by default!"

        # ---- Case 2: Fail-closed checks (DCP=4 on TP=4, and non-contiguous DCP ranks) ----
        mod._TQ_IDXSPLIT = None
        mod._tq_idxsplit_said = False
        op_dcp4 = SimpleNamespace(
            topk_indices_buffer=buf_main,
            k_cache=SimpleNamespace(prefix="l0"),
            dcp_world_size=4,
            dcp_rank=rank,
            use_fp4_cache=False,
            topk_tokens=topk_tokens,
        )
        mod._tq_idxsplit_register(op_dcp4)
        assert mod._TQ_IDXSPLIT is None, "DCP=4 on TP=4 (n_replicas=1) must stay OFF"

        # Non-contiguous DCP group [0, 2] / [1, 3] must fail closed cleanly
        mod._TQ_IDXSPLIT = None
        mod._tq_idxsplit_said = False
        bad_dcp = _FakeGroup(dcp_pg_0, [0, 2] if rank % 2 == 0 else [1, 3], rank // 2)
        mod.get_dcp_group = lambda: bad_dcp
        mod._tq_idxsplit_register(op0)
        assert mod._TQ_IDXSPLIT is None, "Non-contiguous DCP ranks must fail closed OFF"

        # ---- Case 3: TP=4, DCP=1 regression check ----
        mod._TQ_IDXSPLIT = None
        mod._tq_idxsplit_said = False
        op_dcp1 = SimpleNamespace(
            topk_indices_buffer=buf_main,
            k_cache=SimpleNamespace(prefix="l0"),
            dcp_world_size=1,
            dcp_rank=0,
            use_fp4_cache=False,
            topk_tokens=topk_tokens,
        )
        mod._tq_idxsplit_register(op_dcp1)
        st1 = mod._TQ_IDXSPLIT
        assert st1 is not None and st1.dcp_world == 1 and st1.n_replicas == 4
        torch.manual_seed(999)
        num_rows, ctx, dim = 17, 32, 16
        q_quant = torch.randn((num_rows, dim))
        weights = torch.ones((num_rows, 1))
        kv_cache = torch.randn((ctx, dim))
        kq = torch.zeros((ctx, dim))
        ks = torch.ones((ctx, 1))
        ch = SimpleNamespace(
            token_start=0,
            token_end=num_rows,
            skip_kv_gather=False,
            total_seq_lens=ctx,
            local_total_seq_lens=ctx,
            max_local_total_seq_lens=ctx,
            num_reqs=1,
            block_table=None,
            local_cu_seq_lens=None,
            cu_seqlen_ks=torch.zeros((num_rows,), dtype=torch.int32),
            cu_seqlen_ke=torch.full((num_rows,), ctx, dtype=torch.int32),
        )
        ref1 = torch.full((num_rows, topk_tokens), -1, dtype=torch.int32)
        fake_gather(kv_cache, kq, ks, None, None)
        lg1 = fake_mqa_logits((q_quant, None), (kq, ks.squeeze(-1)), weights, ch.cu_seqlen_ks, ch.cu_seqlen_ke)
        fake_topk(lg1, ch.cu_seqlen_ks, ch.cu_seqlen_ke, ref1, num_rows, 0, 0, topk_tokens)

        out1 = torch.full((num_rows, topk_tokens), -1, dtype=torch.int32)
        mod._tq_idxsplit_layers[int(out1.data_ptr())] = ["l0", "l1"]
        done1 = mod._tq_idxsplit_prefill(
            st1, "l0", SimpleNamespace(chunks=[ch]), kv_cache, q_quant, None, weights, kq, ks, out1, topk_tokens, False, 1
        )
        assert done1 == {id(ch)} and torch.equal(out1, ref1), "DCP=1 regression mismatch!"
    finally:
        dist.destroy_process_group()


def main() -> None:
    with tempfile.NamedTemporaryFile(delete=False) as tf:
        init_file = tf.name
    os.unlink(init_file)
    try:
        mp.spawn(_worker, args=(4, init_file), nprocs=4, join=True)
    finally:
        if os.path.exists(init_file):
            os.unlink(init_file)
    print("PASS: 4-rank gloo CPU proofs for DCP=2 (aligned, odd/asym, zero-shard, L78 guard), fail-closed topology, and DCP=1!")


if __name__ == "__main__":
    main()
