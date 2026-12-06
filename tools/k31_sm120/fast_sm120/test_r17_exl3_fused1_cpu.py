#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""100% CPU-Only Verification Suite for Kimi-K3.1-Pro r17 EXL3 Fused-1 (1-Launch + Scatter-Zero + Dual).

ZERO GPU access (`CUDA_VISIBLE_DEVICES=""`, `assert not torch.cuda.is_available()`).
Tests:
  1. `exl3_k6_3word_decode_host_ref`: exact 24+8 lane SMEM slot packing + 3-word `SHF.R.U64` codeword
     extraction vs `Exl3Win<6>` reference math across all 32 lanes (including odd lanes `sh in {32, 36}`
     and `lane=31` sentinel check proving word 48 is shifted out).
  2. `pick_k_splits_fused1_host`: enforces `nblk % ks == 0`, strict Wave-1 `MB * ks <= 752`,
     `partials_cap`, and `exl3_fused1_set_ks` override across all 16 K3.1 shapes + dual shapes + edges.
  3. Mathematical zero-bank-conflict & bit-exact roundtrip proofs:
     - Swizzled `s_bfrag[2][8][32]` (`swz = ((subk & 3) << 2) | (subk >> 2)`) write/read bijection
     - Padded `red[8][132]` zero-bank-conflict write & 16B-aligned read
     - `scatter_zero` disjointness & full coverage across `tp_rank = 0..7` and unaligned edges
  4. Python runtime & vLLM `mla.py` / `dsa.py` wiring:
     - `can_exl3_dual` guard matrix & `exl3_gemv_sm120` backward-compatible optional args
     - End-to-end CPU mock execution of patched `MultiHeadLatentAttentionWrapper.forward` &
       `KimiK3DSAIndexer.forward` proving Group A (`fused_qkv_a + g_proj` + `r16` `_precomp_wkv`),
       Group B (`q_b + wq_index`), `dcp_q_replicate=True` guard, and `ShardQ` prefill preservation!
  5. `cuobjdump --dump-resource-usage` (`ALL STACK=0 LOCAL=0`, `ALL fused1* REG<=64 SHARED<=16384`),
     `readelf -d` (0 `libcuda.so` link dependency), and `r13` SASS symbol compatibility!
"""
from __future__ import annotations

import inspect
import os
import re
import struct
import subprocess
import sys
from pathlib import Path

import torch

assert not os.environ.get("CUDA_VISIBLE_DEVICES"), "Must run with CUDA_VISIBLE_DEVICES=''!"
assert not torch.cuda.is_available(), "CUDA must NOT be available in CPU-only verification!"

# Always prioritize installed container runtime ahead of the repo script directory!
for p in ("/usr/local/lib/python3.14/dist-packages", "/opt/vllm-moet/k31_fast_sm120"):
    if os.path.isdir(p):
        while p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)

import k31_exl3_linear_sm120 as exl3

# All 16 real Kimi-K3.1-Pro + DSpark EXL3 K=6 shapes (from rank0_meta.json + replicated_meta.json)
K31_ALL_16_SHAPES: tuple[tuple[str, int, int, int], ...] = (
    # (name, M, orig_m, K)
    ("kda_in_proj_qkvgfab",  6144, 6144,  7168),
    ("o_proj",               7168, 7168,  1536),
    ("shared_gate_up",       1536, 1536,  7168),
    ("dsa_g_proj",           1536, 1536,  7168),
    ("dsa_fused_qkv_a",      1536, 1536,  7168),
    ("shared_down",          7168, 7168,   768),
    ("routed_down",           512,  448,  7168),
    ("routed_up",             896,  896,  3584),
    ("mla_q_b_proj",         2304, 2304,  1536),
    ("dsa_indexer_wq",       4096, 4096,  1536),
    ("dspark_mlp_gate_up",   3584, 3584,  7168),
    ("dspark_mlp_down",      7168, 7168,  1792),
    ("dspark_fused_qkv_a",   1536, 1536,  7168),
    ("layer0_mlp_gate_up",   8448, 8448,  7168),
    ("layer0_mlp_down",      7168, 7168,  4224),
    ("dspark_context_proj",  7168, 7168, 35840),
)


def _exl3_win6_cw_ref(tile_u32: list[int], lane: int) -> list[int]:
    """Exact reference codeword extraction from `Exl3Win<6>` in `k31_exl3_linear_sm120.cu`."""
    NW, KB, NCW, NGRP = 48, 6, 4, 2
    cw = [0] * 8
    for g in range(NGRP):
        t = lane * 8 + g * NCW
        b0 = (t + 257) * KB - 16
        b2 = b0 + (NCW - 1) * KB + 16
        i0 = b0 >> 5
        i2 = (b2 - 1) >> 5
        s2 = ((i2 + 1) << 5) - b2
        ia = i0 % NW
        ib = i2 % NW
        m = (tile_u32[ia] << 32) | tile_u32[ib]
        for j in range(NCW):
            cw[g * NCW + j] = (m >> (s2 + (NCW - 1 - j) * KB)) & 0xFFFF
    return cw


def test_1_3word_decode_host_ref() -> None:
    print("\n[TEST 1] exl3_k6_3word_decode_host_ref (SHF.R.U64 + 24+8 lane SMEM ring) vs Exl3Win<6>", flush=True)
    ext = exl3.exl3_ext()
    assert hasattr(ext, "exl3_k6_3word_decode_host_ref")

    gen = torch.Generator().manual_seed(20261205)

    # 1a. Single-tile [96] edge cases (all-0, all-1, alternating, random) — sentinel proves lane=31 ignores word 48!
    edge_tiles = [
        torch.zeros((96,), dtype=torch.int16),
        torch.full((96,), -1, dtype=torch.int16),
        torch.tensor([0x5555 if (i & 1) else 0x2AAA for i in range(96)], dtype=torch.int16),
        torch.randint(-32768, 32768, (96,), dtype=torch.int16, generator=gen),
    ]
    for idx, tile in enumerate(edge_tiles):
        got = ext.exl3_k6_3word_decode_host_ref(tile)
        assert tuple(got.shape) == (32, 8) and got.dtype == torch.int32
        raw_bytes = tile.numpy().tobytes()
        u32 = list(struct.unpack("<48I", raw_bytes))
        for lane in range(32):
            ref = _exl3_win6_cw_ref(u32, lane)
            assert got[lane].tolist() == ref, f"Edge tile {idx} lane {lane}: {got[lane].tolist()} != {ref}"

    # 1b. Batched 2-tile pairs [200, 96] (100 pairs = 6,400 tile-lanes = 51,200 codewords!)
    tiles = torch.randint(-32768, 32768, (200, 96), dtype=torch.int16, generator=gen)
    got_batch = ext.exl3_k6_3word_decode_host_ref(tiles)
    assert tuple(got_batch.shape) == (200, 32, 8)
    for t in range(200):
        u32 = list(struct.unpack("<48I", tiles[t].numpy().tobytes()))
        for lane in range(32):
            ref = _exl3_win6_cw_ref(u32, lane)
            assert got_batch[t, lane].tolist() == ref, f"Batch tile {t} lane {lane} mismatch!"

    # 1c. Odd batch count [3, 96] + uint16 dtype check
    tiles_u16 = tiles[:3].view(torch.uint16).contiguous()
    got_u16 = ext.exl3_k6_3word_decode_host_ref(tiles_u16)
    assert torch.equal(got_u16, got_batch[:3])
    print("  [PASS] 0 mismatches across 52,224 codewords (all 32 lanes, odd sh=32/36, lane=31 sentinel, 24+8 SMEM)!", flush=True)


def test_2_pick_k_splits_fused1_host() -> None:
    print("\n[TEST 2] pick_k_splits_fused1_host (nblk%ks==0, Wave-1 MB*ks<=752, partials_cap, KS override)", flush=True)
    ext = exl3.exl3_ext()
    assert hasattr(ext, "pick_k_splits_fused1_host")
    assert hasattr(ext, "exl3_fused1_set_ks")

    default_cap = 16 * 16 * 8448  # 2,162,688 floats (default _DevScratch.partials)
    ext.exl3_fused1_set_ks(0)

    all_cases = list(K31_ALL_16_SHAPES) + [
        ("dual_A_qa_g",   3072, 3072, 7168),
        ("dual_B_qb_wq",  6400, 6400, 1536),
        ("k128_fastpath", 1536, 1536,  128),
    ]
    for name, M, _orig_m, K in all_cases:
        MB = M // 128
        nblk = K // 128
        ks = int(ext.pick_k_splits_fused1_host(M, K, default_cap))
        assert ks >= 1 and (nblk % ks) == 0, f"{name}: invalid ks={ks} for nblk={nblk}"
        assert MB * ks <= 752, f"{name}: Wave-1 violated MB*ks={MB*ks} > 752!"
        if ks > 1:
            assert ks * 8 * M <= default_cap, f"{name}: partials_cap violated!"
        if K == 128:
            assert ks == 1, f"K=128 must select ks=1 fast path, got {ks}"
        print(f"    {name:20s} M={M:5d} K={K:5d} -> ks={ks:2d} (CTAs={MB*ks:3d}/752, blk/cta={nblk//ks:2d})", flush=True)

    # Tight partials_cap test: force fallback to smaller valid divisor or ks=1
    assert int(ext.pick_k_splits_fused1_host(6144, 7168, 0)) == 1
    ks_tight = int(ext.pick_k_splits_fused1_host(512, 7168, 16 * 8 * 512))
    assert (56 % ks_tight) == 0 and ks_tight * 8 * 512 <= 16 * 8 * 512 and ks_tight == 14

    # Huge M > 752*128 -> must clamp cleanly to ks=1 without crash
    assert int(ext.pick_k_splits_fused1_host(1024 * 128, 7168, 10**9)) == 1

    # Explicit VLLM_MOET_K31_EXL3_FUSED1_KS override tests
    assert ext.exl3_fused1_set_ks(8) == 8
    assert int(ext.pick_k_splits_fused1_host(6144, 7168, default_cap)) == 8  # valid divisor of 56
    assert int(ext.pick_k_splits_fused1_host(7168, 1536, default_cap)) != 8  # 8 does NOT divide 12 -> auto fallback
    assert ext.exl3_fused1_set_ks(1) == 1
    assert int(ext.pick_k_splits_fused1_host(6144, 7168, default_cap)) == 1
    assert ext.exl3_fused1_set_ks(0) == 0
    print("  [PASS] pick_k_splits_fused1_host verified across all 16+3 shapes, tight caps & KS override!", flush=True)


def test_3_swizzle_red_and_scatter_zero_proofs() -> None:
    print("\n[TEST 3] Zero-bank-conflict s_bfrag swizzle, red[8][132], & scatter_zero disjointness proofs", flush=True)

    # 3a. Prove s_bfrag[2][8][32] (uint2) swz = ((subk & 3) << 2) | (subk >> 2) has 0-way bank conflicts
    #     on WRITE 1, WRITE 2, and uint2 READ, AND matches k_exl3_bfrag_bf16 layout bit-for-bit!
    s_bfrag_u32 = [[0] * 64 for _ in range(8)]  # [subk][64 uint32] = [subk][32 uint2]
    ref_bfrag = [[[0, 0] for _ in range(32)] for _ in range(8)]  # [subk][lane][w]

    for tok in range(8):
        banks_w1, banks_w2 = set(), set()
        for lane in range(32):
            # Unique tagged values for (tok, 4*lane + 0..3)
            h01 = (tok << 16) | (lane * 4 + 0)
            h23 = (tok << 16) | (lane * 4 + 2)
            subk = lane >> 2
            swz = ((subk & 3) << 2) | (subk >> 2)
            w = (lane >> 1) & 1
            l0 = (tok << 2) | ((lane & 1) << 1)

            idx1 = ((l0 ^ swz) << 1) | w
            idx2 = (((l0 + 1) ^ swz) << 1) | w
            # Each row is 64 uint32 = 0 mod 32 banks -> bank depends ONLY on idx % 32!
            banks_w1.add(idx1 % 32)
            banks_w2.add(idx2 % 32)
            s_bfrag_u32[subk][idx1] = h01
            s_bfrag_u32[subk][idx2] = h23

            # Exact k_exl3_bfrag_bf16 reference store
            tig = (lane & 1) * 2
            ref_bfrag[subk][tok * 4 + tig][w] = h01
            ref_bfrag[subk][tok * 4 + tig + 1][w] = h23

        assert len(banks_w1) == 32, f"tok={tok} Write 1 bank conflict: {len(banks_w1)} unique banks"
        assert len(banks_w2) == 32, f"tok={tok} Write 2 bank conflict: {len(banks_w2)} unique banks"

    for subk in range(8):
        swz = ((subk & 3) << 2) | (subk >> 2)
        for half_start in (0, 16):
            read_banks = set()
            for lane in range(half_start, half_start + 16):
                col = lane ^ swz
                read_banks.add((2 * col) % 32)
                read_banks.add((2 * col + 1) % 32)
                qx = s_bfrag_u32[subk][2 * col]
                qy = s_bfrag_u32[subk][2 * col + 1]
                assert [qx, qy] == ref_bfrag[subk][lane], f"s_bfrag mismatch at subk={subk} lane={lane}"
            assert len(read_banks) == 32, f"subk={subk} half={half_start} LDS.64 bank conflict!"

    # 3b. Prove red[8][132] write bank-conflict freedom across all 8 warps x 32 lanes
    for warp in range(8):
        for off_tok in (0, 1):
            for off_f in (0, 8):
                banks = set()
                for lane in range(32):
                    gid = lane >> 2
                    tig = lane & 3
                    row = 2 * tig + off_tok
                    col = warp * 16 + gid + off_f
                    banks.add((row * 132 + col) % 32)
                assert len(banks) == 32, f"red[8][132] bank conflict: {len(banks)} unique banks"

    # 3c. Prove exl3_zero_scatter_non_owned covers exact complement of [col_offset, col_offset + orig_m)
    for orig_m, M, tp_size in [(448, 512, 8), (128, 128, 4), (450, 512, 8)]:  # includes non-8-aligned fallback!
        MB = M // 128
        scatter_total_m = orig_m * tp_size
        vec16 = (orig_m % 8 == 0) and (scatter_total_m % 8 == 0)
        for tp_rank in range(tp_size):
            col_offset = tp_rank * orig_m
            owned = set(range(col_offset, col_offset + orig_m))
            zeroed: list[int] = []
            if vec16 and (col_offset % 8 == 0):
                L8, O8, Z8 = col_offset >> 3, orig_m >> 3, (scatter_total_m - orig_m) >> 3
                for bm in range(MB):
                    for lane in range(32):
                        z = bm * 32 + lane
                        while z < Z8:
                            c8 = z if z < L8 else (z + O8)
                            zeroed.extend(range(c8 * 8, c8 * 8 + 8))
                            z += MB * 32
            else:
                Z = scatter_total_m - orig_m
                for bm in range(MB):
                    for lane in range(32):
                        z = bm * 32 + lane
                        while z < Z:
                            c = z if z < col_offset else (z + orig_m)
                            zeroed.append(c)
                            z += MB * 32
            assert len(zeroed) == len(set(zeroed)), "Duplicate zero writes detected!"
            zeroed_set = set(zeroed)
            assert zeroed_set.isdisjoint(owned), f"OVERLAP with owned columns at tp_rank={tp_rank}!"
            assert zeroed_set | owned == set(range(scatter_total_m)), "Incomplete scatter column coverage!"

    print("  [PASS] s_bfrag swizzle (0-conflict, bit-exact), red[8][132] (0-conflict), & scatter_zero (exact partition) PROVEN!", flush=True)


def test_4_python_and_vllm_mla_dsa_wiring() -> None:
    print("\n[TEST 4] Python API, can_exl3_dual guards, & patched vLLM mla.py / dsa.py Group A+B+r16+ShardQ wiring", flush=True)
    ext = exl3.exl3_ext()
    for sym in (
        "exl3_gemv_sm120",
        "exl3_gemv_k6_fused1_dual_sm120",
        "pick_k_splits_fused1_host",
        "exl3_k6_3word_decode_host_ref",
        "exl3_fused1_set_ks",
        "exl3_fused1_set_keep_sass",
        "exl3_fused1_info",
        "exl3_sass_k6_warmup",
    ):
        assert hasattr(ext, sym), f"Missing PyBind11 export: {sym}"

    # Verify runtime diagnostics & KEEP_SASS setter roundtrip
    assert ext.exl3_fused1_set_keep_sass(True) is True and ext.exl3_fused1_info()["keep_sass"] is True
    assert ext.exl3_fused1_set_keep_sass(False) is False and ext.exl3_fused1_info()["keep_sass"] is False

    # Verify can_exl3_dual safely rejects CPU / invalid inputs
    class _StubLin(torch.nn.Module):
        def __init__(self, w: torch.Tensor, tail: torch.Tensor | None = None, bits: int = 6):
            super().__init__()
            self.w = w
            self.tail = tail
            self.calls = 0
            self.bias = None
            orig_m = int(w.shape[0])
            tail_m = int(tail.shape[0]) if tail is not None else 0
            self._exl3 = {
                "trellis": torch.zeros((orig_m // 16, w.shape[1] // 16, bits * 16), dtype=torch.int16),
                "suh": torch.ones((w.shape[1],), dtype=torch.float16),
                "svh": torch.ones((orig_m,), dtype=torch.float16),
                "orig_m": orig_m,
                "total_m": orig_m + tail_m,
                "tail_bf16": tail,
                "bits": bits,
            }

        def forward(self, x: torch.Tensor):
            self.calls += 1
            y = torch.mm(x, self.w.t())
            if self.tail is not None:
                y = torch.cat([y, torch.mm(x, self.tail.t())], dim=-1)
            return y, None

    torch.manual_seed(17)
    x_cpu = torch.randn((4, 256), dtype=torch.bfloat16)
    l1 = _StubLin(torch.randn((128, 256), dtype=torch.bfloat16) * 0.02,
                  tail=torch.randn((80, 256), dtype=torch.bfloat16) * 0.02)
    l2 = _StubLin(torch.randn((128, 256), dtype=torch.bfloat16) * 0.02)
    assert exl3.can_exl3_dual(l1, l2, x_cpu) is False  # CPU tensor must be rejected safely!
    assert exl3.can_exl3_dual(l1, None, x_cpu) is False

    # Verify patched KimiK3DSAIndexer.forward signature preserves precomp_wkv AND adds precomp_index_q!
    from vllm.model_executor.layers.mla import MultiHeadLatentAttentionWrapper
    from vllm.models.kimi_k3.nvidia.dsa import KimiK3DSAIndexer

    sig = inspect.signature(KimiK3DSAIndexer.forward)
    assert "precomp_wkv" in sig.parameters, f"Lost r16 precomp_wkv in KimiK3DSAIndexer.forward: {sig}"
    assert "precomp_index_q" in sig.parameters, f"Missing r17 precomp_index_q in KimiK3DSAIndexer.forward: {sig}"

    # Exercise ACTUAL patched MultiHeadLatentAttentionWrapper.forward & KimiK3DSAIndexer.forward on CPU!
    # Dimensions (scaled down by 8x for instant CPU execution, exact K3.1 structure):
    #   hidden=256, q_lora=128, kv_lora=64, qk_rope=16 (kv_a=80), wkv_index=48 (head_dim=32, idx_heads=16)
    #   q_b=128 (4 heads * 32 qk_head_dim), g_proj=128 (4 heads * 32 v_head_dim), wq_index=512 (16 * 32)
    T, H_DIM, Q_LORA, KV_LORA, QK_ROPE, QK_NOPE, V_DIM, N_HEADS = 4, 256, 128, 64, 16, 16, 32, 4
    IDX_H, IDX_D = 16, 32
    QK_DIM = QK_NOPE + QK_ROPE

    w_qa = torch.randn((Q_LORA, H_DIM), dtype=torch.bfloat16) * 0.05
    w_kva = torch.randn((KV_LORA + QK_ROPE, H_DIM), dtype=torch.bfloat16) * 0.05
    w_wkv = torch.randn((IDX_D + IDX_H, H_DIM), dtype=torch.bfloat16) * 0.05
    w_g = torch.randn((N_HEADS * V_DIM, H_DIM), dtype=torch.bfloat16) * 0.05
    w_qb = torch.randn((N_HEADS * QK_DIM, Q_LORA), dtype=torch.bfloat16) * 0.05
    w_wq = torch.randn((IDX_H * IDX_D, Q_LORA), dtype=torch.bfloat16) * 0.05
    w_o = torch.randn((H_DIM, N_HEADS * V_DIM), dtype=torch.bfloat16) * 0.05

    class _DummyIndexer(torch.nn.Module):
        forward = KimiK3DSAIndexer.forward  # Use ACTUAL patched method!

        def __init__(self, shardq_rows: torch.Tensor | None = None):
            super().__init__()
            self.index_num_heads = IDX_H
            self.index_head_dim = IDX_D
            self.index_rope_dim = 0
            self.use_fused_k_insert = True
            self._rows = shardq_rows
            self.wq_index = _StubLin(w_wq)
            self.wkv_index = _StubLin(w_wkv)
            self.seen_index_q = None
            self.seen_index_k = None
            self.seen_index_w = None

        def _shardq_indexer_rows(self):
            return self._rows

        def _fused_k_insert(self, index_k, num_tokens):
            self.seen_index_k = index_k.clone()

        def score(self, hidden_states, index_q, index_weights, index_k):
            self.seen_index_q = index_q.clone()
            self.seen_index_w = index_weights.clone()
            return index_q

    class _DummyAttnImpl:
        def record_logical_topk_ready(self):
            pass

    class _DummyMLAAttn(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.impl = _DummyAttnImpl()

        def forward(self, q, kv_c_normed, k_pe, output_shape, q_dcp_replicated=None):
            # Deterministic function of q, kv_c_normed, k_pe -> [T, N_HEADS * V_DIM]
            return (q.reshape(output_shape[0], -1) + kv_c_normed.repeat(1, 2) + k_pe.reshape(output_shape[0], -1).repeat(1, 8))

    def _build_mla_mock(dcp_q_replicate: bool = False, shardq_rows: torch.Tensor | None = None):
        m = object.__new__(MultiHeadLatentAttentionWrapper)
        torch.nn.Module.__init__(m)
        m.q_lora_rank = Q_LORA
        m.kv_lora_rank = KV_LORA
        m.qk_rope_head_dim = QK_ROPE
        m.qk_nope_head_dim = QK_NOPE
        m.qk_head_dim = QK_DIM
        m.v_head_dim = V_DIM
        m.num_heads = N_HEADS
        m.fuse_qkv_rmsnorm = False
        m.dcp_q_replicate = dcp_q_replicate
        m.is_sparse = True
        m.skip_topk = False
        m.rotary_emb = None
        m.indexer_rope_emb = None
        m.fused_qkv_a_proj = _StubLin(w_qa, tail=torch.cat([w_kva, w_wkv], dim=0))
        m.g_proj = _StubLin(w_g)
        m.q_a_layernorm = lambda t: t * 0.9
        m.kv_a_layernorm = lambda t: t * 0.8
        m.q_b_proj = _StubLin(w_qb)
        m.q_b_proj.group_size = 1
        m.q_b_proj._local_view = lambda t: t
        m.o_proj = _StubLin(w_o)
        m.indexer = _DummyIndexer(shardq_rows=shardq_rows)
        m.mla_attn = _DummyMLAAttn()
        return m

    hs = torch.randn((T, H_DIM), dtype=torch.bfloat16)
    pos = torch.arange(T, dtype=torch.int64)

    # Reference run: dual disabled (can_exl3_dual -> False on CPU)
    mla_ref = _build_mla_mock(dcp_q_replicate=False)
    out_ref = mla_ref.forward(pos, hs)
    assert mla_ref.fused_qkv_a_proj.calls == 1 and mla_ref.g_proj.calls == 1
    assert mla_ref.q_b_proj.calls == 1 and mla_ref.indexer.wq_index.calls == 1
    assert mla_ref.indexer.wkv_index.calls == 0  # r16 precomp_wkv already saved wkv_index!

    # Dual-enabled run: monkeypatch can_exl3_dual & exl3_apply_dual on CPU to exercise ACTUAL mla.py/dsa.py branches!
    dual_calls: list[tuple[int, int]] = []
    orig_can = exl3.can_exl3_dual
    orig_apply = exl3.exl3_apply_dual
    try:
        def _cpu_can_dual(la, lb, x_in):
            return (la is not None and lb is not None and hasattr(la, "_exl3") and hasattr(lb, "_exl3")
                    and int(x_in.shape[0]) <= 8)

        def _cpu_apply_dual(la, lb, x_in):
            dual_calls.append((la._exl3["orig_m"], lb._exl3["orig_m"]))
            y1 = torch.mm(x_in, la.w.t())
            if la.tail is not None:
                y1 = torch.cat([y1, torch.mm(x_in, la.tail.t())], dim=-1)
            y2 = torch.mm(x_in, lb.w.t())
            return y1, y2

        exl3.can_exl3_dual = _cpu_can_dual
        exl3.exl3_apply_dual = _cpu_apply_dual

        # 4a. Normal DSA decode (Group A + Group B + r16 precomp_wkv!)
        mla_dual = _build_mla_mock(dcp_q_replicate=False)
        out_dual = mla_dual.forward(pos, hs)
        assert torch.equal(out_dual, out_ref), "Dual Group A+B output differs from reference!"
        assert torch.equal(mla_dual.indexer.seen_index_q, mla_ref.indexer.seen_index_q)
        assert torch.equal(mla_dual.indexer.seen_index_k, mla_ref.indexer.seen_index_k)
        assert torch.equal(mla_dual.indexer.seen_index_w, mla_ref.indexer.seen_index_w)
        assert len(dual_calls) == 2, f"Expected 2 dual calls (Group A + Group B), got {dual_calls}"
        assert mla_dual.fused_qkv_a_proj.calls == 0 and mla_dual.g_proj.calls == 0
        assert mla_dual.q_b_proj.calls == 0 and mla_dual.indexer.wq_index.calls == 0
        assert mla_dual.indexer.wkv_index.calls == 0

        # 4b. dcp_q_replicate=True MUST skip Group B while keeping Group A!
        dual_calls.clear()
        mla_dcp = _build_mla_mock(dcp_q_replicate=True)
        out_dcp = mla_dcp.forward(pos, hs)
        assert torch.equal(out_dcp, out_ref)
        assert len(dual_calls) == 1, f"dcp_q_replicate=True must ONLY fire Group A, got {dual_calls}"
        assert mla_dcp.q_b_proj.calls == 1 and mla_dcp.indexer.wq_index.calls == 1

        # 4c. ShardQ rows slicing preserved bit-identically!
        rows = torch.tensor([0, 2], dtype=torch.int64)
        dual_calls.clear()
        mla_sq_dual = _build_mla_mock(dcp_q_replicate=False, shardq_rows=rows)
        out_sq_dual = mla_sq_dual.forward(pos, hs)
        exl3.can_exl3_dual = orig_can
        mla_sq_ref = _build_mla_mock(dcp_q_replicate=False, shardq_rows=rows)
        out_sq_ref = mla_sq_ref.forward(pos, hs)
        assert torch.equal(out_sq_dual, out_sq_ref)
        assert tuple(mla_sq_dual.indexer.seen_index_q.shape) == (2, IDX_H, IDX_D)
        assert torch.equal(mla_sq_dual.indexer.seen_index_q, mla_sq_ref.indexer.seen_index_q)
        assert torch.equal(mla_sq_dual.indexer.seen_index_w, mla_sq_ref.indexer.seen_index_w)
    finally:
        exl3.can_exl3_dual = orig_can
        exl3.exl3_apply_dual = orig_apply

    print("  [PASS] Group A+B dual wiring, r16 precomp_wkv preservation, dcp_q_replicate guard, & ShardQ row-slicing ALL PASS!", flush=True)


def test_5_cuobjdump_and_r13_compat() -> None:
    print("\n[TEST 5] cuobjdump (STACK=0, LOCAL=0, fused1 REG<=64, SHARED<=16384) & 0 libcuda.so link audit", flush=True)
    so_path = Path("/opt/vllm-moet/k31_fast_sm120/ext/k31_exl3_linear_sm120/k31_exl3_linear_sm120.so")
    assert so_path.is_file(), f"Missing {so_path}"

    out = subprocess.check_output(["cuobjdump", "--dump-resource-usage", str(so_path)], text=True)
    cur_fn = "<unknown>"
    n_total, n_fused1 = 0, 0
    max_reg_all, max_reg_f1, max_sh_f1 = 0, 0, 0
    for ln in out.splitlines():
        s = ln.strip()
        if s.startswith("Function "):
            cur_fn = s[len("Function ") :].rstrip(":")
            n_total += 1
        elif "REG:" in s and "STACK:" in s and "LOCAL:" in s:
            reg = int(re.search(r"REG:(\d+)", s).group(1))
            st = int(re.search(r"STACK:(\d+)", s).group(1))
            lo = int(re.search(r"LOCAL:(\d+)", s).group(1))
            m_sh = re.search(r"SHARED:(\d+)", s)
            sh = int(m_sh.group(1)) if m_sh else 0
            max_reg_all = max(max_reg_all, reg)
            assert st == 0 and lo == 0, f"Register spill in {cur_fn}: {s}"
            if "k_exl3_gemv_k6_fused1" in cur_fn:
                n_fused1 += 1
                max_reg_f1 = max(max_reg_f1, reg)
                max_sh_f1 = max(max_sh_f1, sh)
                assert reg <= 64, f"REG>{64} in {cur_fn}: REG={reg}"
                assert sh <= 16384, f"SHARED>16384 in {cur_fn}: SHARED={sh}"
    assert n_total > 0 and n_fused1 == 8, f"Expected 8 fused1 kernels, found {n_fused1} (total={n_total})"

    # Verify ZERO link-time libcuda.so dependency
    rd = subprocess.check_output(["readelf", "-d", str(so_path)], text=True)
    bad = [ln for ln in rd.splitlines() if "(NEEDED)" in ln and "libcuda.so" in ln]
    assert not bad, f"Unexpected libcuda.so NEEDED: {bad}"

    # Verify r13 SASS info still works on CPU
    sass_info = exl3.exl3_ext().exl3_sass_k6_info()
    assert len(sass_info["shapes"]) == 8
    print(
        f"  [PASS] {so_path.name}: {n_total} kernels (STACK=0, LOCAL=0), {n_fused1} fused1 kernels "
        f"(max_REG={max_reg_f1}<=64, max_SHARED={max_sh_f1}B<=16384B), 0 libcuda.so link!",
        flush=True,
    )


def main() -> int:
    print("=" * 80, flush=True)
    print("  K3.1 r17 EXL3 FUSED-1 (1-LAUNCH + SCATTER-ZERO + DUAL) — CPU-ONLY SUITE", flush=True)
    print("=" * 80, flush=True)
    test_1_3word_decode_host_ref()
    test_2_pick_k_splits_fused1_host()
    test_3_swizzle_red_and_scatter_zero_proofs()
    test_4_python_and_vllm_mla_dsa_wiring()
    test_5_cuobjdump_and_r13_compat()
    print("\n" + "=" * 80, flush=True)
    print("  ALL 5/5 r17 EXL3 FUSED-1 CPU-ONLY TESTS PASSED (ZERO GPU TOUCHED)", flush=True)
    print("=" * 80, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
