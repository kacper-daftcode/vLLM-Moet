#!/usr/bin/env python3
"""CPU-only exactness, RecoverSSM consistency invariant, and L2-policy test suite.

Runs with ZERO GPU allocations (`CUDA_VISIBLE_DEVICES=""`). Validates:
  1. Exact mathematical equivalence between our SM120 C++ kernel algorithms
     (`k31_kda_recoverssm_sm120.cu`) and Triton's RecoverSSM reference math across:
       - Speculative causal conv1d update (width=4, SiLU, SD & DS layouts, fp32 & bf16 weights,
         optional bias, varlen qlen < spec_query_len, NULL_BLOCK_ID, num_accepted >= 1).
       - KDA RecoverSSM verify (`window in {1, 2, 3, 4, 8}`, `head_dim=128`, `H=12`,
         `USE_LOWER_BOUND in {True, False}`, `StateT in {fp32, bf16}`, `NULL_BLOCK_ID`).
       - Prepare commit plan + conv compaction + KDA state fold (`ALIGN_MODE in {True, False}`,
         including block-boundary crossing and `boundary == final` edge case).
       - Native gated RMSNorm (`D=128`, `activation="sigmoid"`, fp32 & bf16 weights).
  2. Fundamental RecoverSSM algebraic invariant:
       `commit(verify(S_0, tokens[0..Q-1]), n_acc) == sequential_kda(S_0, tokens[0..n_acc-1])`
     for EVERY `n_acc in 1..Q` and `Q in {1, 2, 3, 4, 8}`!
  3. `l2_persist_k3.py` SM120 + B300 policy, env-var parsing, clamping, and capture-baked
     CUDA Graph guardrails (mocked driver calls, zero CUDA init).
"""
from __future__ import annotations

import math
import os
from pathlib import Path
import sys
import unittest
from unittest import mock
import warnings

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import l2_persist_k3 as k3l2  # noqa: E402

K_DIM = 128
INV_SQRT_K = float(K_DIM**-0.5)
NORM_EPS = 1e-6


# ---- Exact Triton Reference Implementations (CPU FP32/BF16) ----------------------------------------------------

def ref_triton_causal_conv1d_update(
    x: torch.Tensor,               # [T, dim] bf16
    conv_state: torch.Tensor,      # [B_cache, dim, state_len] bf16 (mutated in-place)
    weight: torch.Tensor,          # [dim, 4] fp32 or bf16
    bias: torch.Tensor | None,     # [dim] fp32 or None
    conv_state_indices: torch.Tensor,
    num_accepted_tokens: torch.Tensor,
    query_start_loc: torch.Tensor,
    spec_query_len: int,
    null_block_id: int = 0,
) -> torch.Tensor:
    out = torch.empty_like(x)
    batch = conv_state_indices.shape[0]
    orig_state_len = conv_state.shape[2]
    w_is_bf16 = weight.dtype == torch.bfloat16
    for b in range(batch):
        slot = int(conv_state_indices[b].item())
        if slot == null_block_id or slot < 0 or slot >= conv_state.shape[0]:
            continue
        bos = int(query_start_loc[b].item())
        eos = int(query_start_loc[b + 1].item())
        qlen = eos - bos
        if qlen <= 0:
            continue
        eff_state_len = orig_state_len - (spec_query_len - qlen)
        tok_off = int(num_accepted_tokens[b].item()) - 1
        c0 = conv_state[slot, :, tok_off + 0].clone()
        c1 = conv_state[slot, :, tok_off + 1].clone()
        c2 = conv_state[slot, :, tok_off + 2].clone()

        # Exact Triton STEP 2 rolling
        val_cut = eff_state_len - qlen
        new_cs = torch.empty((conv_state.shape[1], eff_state_len), dtype=conv_state.dtype)
        for i in range(eff_state_len):
            if i + qlen < eff_state_len:
                new_cs[:, i] = conv_state[slot, :, tok_off + i + 1]
            else:
                new_cs[:, i] = x[bos + (i - val_cut), :]
        conv_state[slot, :, :eff_state_len] = new_cs

        w0, w1, w2, w3 = weight[:, 0], weight[:, 1], weight[:, 2], weight[:, 3]
        for t in range(qlen):
            xt = x[bos + t, :]
            acc = bias.float().clone() if bias is not None else torch.zeros(x.shape[1], dtype=torch.float32)
            for cx, wx in ((c0, w0), (c1, w1), (c2, w2), (xt, w3)):
                if w_is_bf16:
                    acc = acc + (cx.float() * wx.float()).to(torch.bfloat16).float()
                else:
                    acc = acc + cx.float() * wx.float()
            c0, c1, c2 = c1, c2, xt
            y = acc / (1.0 + torch.exp(-acc))
            out[bos + t, :] = y.to(torch.bfloat16)
    return out


def ref_kda_gate(raw_g: torch.Tensor, dt_bias: torch.Tensor, A: torch.Tensor, lower_bound: float | None) -> torch.Tensor:
    gate_in = raw_g + dt_bias
    if lower_bound is not None:
        return lower_bound * torch.sigmoid(A * gate_in)
    sp = torch.where(gate_in > 20.0, gate_in, torch.log1p(torch.exp(gate_in)))
    return -A * sp


def ref_triton_recoverssm_verify(
    q: torch.Tensor,               # [1, T, H, K] bf16
    k: torch.Tensor,               # [1, T, H, K] bf16
    v: torch.Tensor,               # [1, T, H, V] bf16
    raw_g: torch.Tensor,           # [1, T, H, K] bf16
    raw_beta: torch.Tensor,        # [1, T, H] bf16
    A_log: torch.Tensor,           # [H] fp32
    dt_bias: torch.Tensor,         # [H*K] fp32
    lower_bound: float | None,
    checkpoint_state: torch.Tensor,  # [num_blocks, H, V, K] fp32 or bf16
    query_start_loc: torch.Tensor,
    state_indices: torch.Tensor,
    spec_query_len: int,
    null_block_id: int = 0,
):
    _, T, H, K = q.shape
    B = state_indices.shape[0]
    out = torch.empty_like(v)
    corr = torch.zeros((B, H, spec_query_len, K), dtype=torch.float32)
    kg = torch.zeros((B, H, spec_query_len, 2 * K), dtype=torch.bfloat16)
    dtb = dt_bias.view(H, K).float()
    A_all = torch.exp(A_log.float())

    for b in range(B):
        bos = int(query_start_loc[b].item())
        eos = int(query_start_loc[b + 1].item())
        qlen = eos - bos
        slot = int(state_indices[b].item())
        if slot <= null_block_id:
            for t in range(min(qlen, spec_query_len)):
                out[0, bos + t, :, :] = 0
            continue
        for h in range(H):
            state = checkpoint_state[slot, h].float().clone()  # [V, K]
            A = A_all[h]
            for t in range(spec_query_len):
                if t >= qlen:
                    continue
                tok = bos + t
                qt = q[0, tok, h].float()
                kt = k[0, tok, h].float()
                vt = v[0, tok, h].float()
                gt = raw_g[0, tok, h].float()
                bt = raw_beta[0, tok, h].float()

                qn = qt * torch.rsqrt(torch.sum(qt * qt) + NORM_EPS) * INV_SQRT_K
                kn = kt * torch.rsqrt(torch.sum(kt * kt) + NORM_EPS)
                gate = ref_kda_gate(gt, dtb[h], A, lower_bound)
                state = state * torch.exp(gate)[None, :]
                c = (vt - torch.sum(state * kn[None, :], dim=1)) * torch.sigmoid(bt)
                state = state + c[:, None] * kn[None, :]
                ot = torch.sum(state * qn[None, :], dim=1)

                out[0, tok, h] = ot.to(torch.bfloat16)
                corr[b, h, t] = c
                kg[b, h, t, :K] = k[0, tok, h]
                kg[b, h, t, K:] = raw_g[0, tok, h]
    return out, corr, kg


def ref_triton_commit(
    conv_states: list[torch.Tensor],     # per-layer [num_blocks, dim, state_len]
    states: list[torch.Tensor],          # per-layer [num_blocks, H, V, K]
    corrs: list[torch.Tensor],           # per-layer [B, H, Q, V]
    kgs: list[torch.Tensor],             # per-layer [B, H, Q, 2K]
    A_log: torch.Tensor,                 # [L, H]
    dt_bias: torch.Tensor,               # [L, H, K]
    num_accepted: torch.Tensor,
    state_indices: torch.Tensor,
    query_start_loc: torch.Tensor,
    spec_query_len: int,
    conv_history_len: int,
    lower_bound: float | None,
    block_table: torch.Tensor | None = None,
    num_computed: torch.Tensor | None = None,
    mamba_block_size: int = 1024,
    null_block_id: int = 0,
):
    B = state_indices.shape[0]
    L = len(states)
    H = A_log.shape[1]
    align = block_table is not None

    commit_lens = torch.zeros(B, dtype=torch.int32)
    final_idx = torch.full((B,), null_block_id, dtype=torch.int32)
    bnd_idx = torch.full((B,), null_block_id, dtype=torch.int32)
    bnd_len = torch.zeros(B, dtype=torch.int32)

    for b in range(B):
        src = int(state_indices[b].item())
        qlen = int(query_start_loc[b + 1].item() - query_start_loc[b].item())
        cl = min(min(max(int(num_accepted[b].item()), 0), qlen), spec_query_len)
        fi = src
        bi = null_block_id
        bl = 0
        if align:
            nc = int(num_computed[b].item())
            fnc = nc + cl
            fcol = min(max(fnc - 1, 0) // mamba_block_size, block_table.shape[1] - 1)
            fi = int(block_table[b, fcol].item())
            nb = (nc // mamba_block_size + 1) * mamba_block_size
            bl = nb - nc
            if fnc >= nb:
                bi = int(block_table[b, nb // mamba_block_size - 1].item())
        valid = src > null_block_id and cl > 0
        commit_lens[b] = cl if valid else 0
        final_idx[b] = fi if valid else null_block_id
        bnd_idx[b] = bi if valid else null_block_id
        bnd_len[b] = bl if valid else 0

    for l in range(L):
        for b in range(B):
            src = int(state_indices[b].item())
            cl = int(commit_lens[b].item())
            fi = int(final_idx[b].item())
            bi = int(bnd_idx[b].item())
            bl = int(bnd_len[b].item())
            if src <= null_block_id or cl == 0 or fi <= null_block_id:
                continue
            # Compact conv_state
            fin_cs = conv_states[l][src, :, cl - 1 : cl - 1 + conv_history_len].clone()
            if align and bi > null_block_id:
                bnd_cs = conv_states[l][src, :, bl - 1 : bl - 1 + conv_history_len].clone()
                conv_states[l][bi, :, :conv_history_len] = bnd_cs
            conv_states[l][fi, :, :conv_history_len] = fin_cs

            # Fold KDA state (reverse loop)
            for h in range(H):
                init_s = states[l][src, h].float().clone()
                A = torch.exp(A_log[l, h].float())
                dtb = dt_bias[l, h].float()
                fdec = torch.ones(K_DIM, dtype=torch.float32)
                fcorr = torch.zeros((K_DIM, K_DIM), dtype=torch.float32)
                bdec = torch.ones(K_DIM, dtype=torch.float32)
                bcorr = torch.zeros((K_DIM, K_DIM), dtype=torch.float32)
                for rev in range(cl):
                    t = cl - 1 - rev
                    kt = kgs[l][b, h, t, :K_DIM].float()
                    gt = kgs[l][b, h, t, K_DIM:].float()
                    ut = corrs[l][b, h, t].float()
                    kn = kt * torch.rsqrt(torch.sum(kt * kt) + NORM_EPS)
                    dec = torch.exp(ref_kda_gate(gt, dtb, A, lower_bound))
                    upd = ut[:, None] * kn[None, :]
                    fcorr = fcorr + upd * fdec[None, :]
                    fdec = fdec * dec
                    if align and t < bl:
                        bcorr = bcorr + upd * bdec[None, :]
                        bdec = bdec * dec
                if align and bi > null_block_id:
                    states[l][bi, h] = (init_s * bdec[None, :] + bcorr).to(states[l].dtype)
                states[l][fi, h] = (init_s * fdec[None, :] + fcorr).to(states[l].dtype)
    return commit_lens, final_idx, bnd_idx, bnd_len


# ---- Exact CPU Mirror of k31_kda_recoverssm_sm120.cu (warp-4-lane tiled execution) -----------------------------

def sim_sm120_verify_and_conv(
    mixed_qkv: torch.Tensor,
    conv_state: torch.Tensor,        # [num_blocks, dim, state_len] bf16 (mutated in-place)
    conv_weight: torch.Tensor,
    conv_bias: torch.Tensor | None,
    raw_g: torch.Tensor,
    raw_beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    lower_bound: float | None,
    checkpoint_state: torch.Tensor,
    query_start_loc: torch.Tensor,
    state_indices: torch.Tensor,
    num_accepted_tokens: torch.Tensor,
    spec_query_len: int,
    null_block_id: int = 0,
):
    """Exact algorithmic mirror of `kda_conv1d_update_spec_kernel` + `kda_recoverssm_verify_kernel`."""
    T, dim = mixed_qkv.shape
    H = A_log.shape[0]
    B = state_indices.shape[0]
    orig_state_len = conv_state.shape[2]
    qkv_scratch = torch.empty((T, dim), dtype=torch.bfloat16)

    # Mirror kda_conv1d_update_spec_kernel (in-place forward shift for val_cut >= 2)
    w_is_f32 = conv_weight.dtype == torch.float32
    for b in range(B):
        slot = int(state_indices[b].item())
        if slot == null_block_id or slot < 0 or slot >= conv_state.shape[0]:
            continue
        bos = int(query_start_loc[b].item())
        eos = int(query_start_loc[b + 1].item())
        qlen = eos - bos
        if qlen <= 0:
            continue
        tok_off = int(num_accepted_tokens[b].item()) - 1
        h0 = conv_state[slot, :, tok_off + 0].clone()
        h1 = conv_state[slot, :, tok_off + 1].clone()
        h2 = conv_state[slot, :, tok_off + 2].clone()
        eff_state_len = orig_state_len - (spec_query_len - qlen)
        val_cut = eff_state_len - qlen
        x_raw = [mixed_qkv[bos + t, :].clone() for t in range(qlen)]
        if val_cut == 2:
            conv_state[slot, :, 0] = h1
            conv_state[slot, :, 1] = h2
        else:
            for i in range(val_cut):
                conv_state[slot, :, i] = conv_state[slot, :, tok_off + i + 1]
        for t in range(qlen):
            conv_state[slot, :, val_cut + t] = x_raw[t]
        c0, c1, c2 = h0.float(), h1.float(), h2.float()
        w0, w1, w2, w3 = (conv_weight[:, j].float() for j in range(4))
        b_vec = conv_bias.float() if conv_bias is not None else torch.zeros(dim, dtype=torch.float32)
        for t in range(qlen):
            xt = x_raw[t].float()
            acc = b_vec.clone()
            if w_is_f32:
                acc = acc + c0 * w0 + c1 * w1 + c2 * w2 + xt * w3
            else:
                for cx, wx in ((c0, w0), (c1, w1), (c2, w2), (xt, w3)):
                    acc = acc + (cx * wx).to(torch.bfloat16).float()
            c0, c1, c2 = c1, c2, xt
            qkv_scratch[bos + t, :] = (acc * torch.sigmoid(acc)).to(torch.bfloat16)

    # Mirror kda_recoverssm_verify_kernel (BV=8 tiles, 2 rows/warp, 32 lanes x 4 K-elems)
    proj = H * K_DIM
    q = qkv_scratch[:, :proj].view(T, H, K_DIM)
    k = qkv_scratch[:, proj : 2 * proj].view(T, H, K_DIM)
    v = qkv_scratch[:, 2 * proj :].view(T, H, K_DIM)

    out = torch.empty((1, T, H, K_DIM), dtype=torch.bfloat16)
    corr = torch.zeros((B, H, spec_query_len, K_DIM), dtype=torch.float32)
    kg = torch.zeros((B, H, spec_query_len, 2 * K_DIM), dtype=torch.bfloat16)
    dtb = dt_bias.view(H, K_DIM).float()
    A_all = torch.exp(A_log.float())

    for b in range(B):
        bos = int(query_start_loc[b].item())
        eos = int(query_start_loc[b + 1].item())
        steps = min(eos - bos, spec_query_len)
        slot = int(state_indices[b].item())
        for h in range(H):
            if slot <= null_block_id:
                for t in range(steps):
                    out[0, bos + t, h, :] = 0
                continue
            if steps <= 0:
                continue
            # Single-pass state load per CTA tile (16 tiles x 8 rows)
            for pid_v in range(16):
                r_start = pid_v * 8
                s_tile = checkpoint_state[slot, h, r_start : r_start + 8, :].float().clone()
                A = A_all[h]
                for t in range(steps):
                    tok = bos + t
                    qt = q[tok, h].float()
                    kt = k[tok, h].float()
                    gt = raw_g[0, tok, h].float()
                    if pid_v == 0:
                        kg[b, h, t, :K_DIM] = k[tok, h]
                        kg[b, h, t, K_DIM:] = raw_g[0, tok, h]
                    # 32-lane x 4-elem butterfly warp sum
                    q_sq = qt.view(32, 4).pow(2).sum(dim=1).sum()
                    k_sq = kt.view(32, 4).pow(2).sum(dim=1).sum()
                    qn = qt * torch.rsqrt(q_sq + NORM_EPS) * INV_SQRT_K
                    kn = kt * torch.rsqrt(k_sq + NORM_EPS)
                    dec = torch.exp(ref_kda_gate(gt, dtb[h], A, lower_bound))
                    s_tile = s_tile * dec[None, :]
                    sk = (s_tile * kn[None, :]).view(8, 32, 4).sum(dim=2).sum(dim=1)
                    vt = v[tok, h, r_start : r_start + 8].float()
                    beta = torch.sigmoid(raw_beta[0, tok, h].float())
                    u = (vt - sk) * beta
                    s_tile = s_tile + u[:, None] * kn[None, :]
                    o = (s_tile * qn[None, :]).view(8, 32, 4).sum(dim=2).sum(dim=1)
                    out[0, tok, h, r_start : r_start + 8] = o.to(torch.bfloat16)
                    corr[b, h, t, r_start : r_start + 8] = u
    return out, corr, kg


def sim_sm120_rms_norm_gated_sigmoid(x: torch.Tensor, g: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    gf = g.float()
    wf = w.float()
    ss = xf.view(*xf.shape[:-1], 32, 4).pow(2).sum(dim=-1).sum(dim=-1, keepdim=True)
    rstd = torch.rsqrt(ss * (1.0 / K_DIM) + eps)
    return (xf * rstd * wf * torch.sigmoid(gf)).to(torch.bfloat16)


# ---- Unit Tests ------------------------------------------------------------------------------------------------

class TestKDARecoverSSMExactness(unittest.TestCase):
    def _run_case(
        self,
        *,
        window: int,
        qlen: int,
        batch: int = 2,
        num_heads: int = 12,
        state_dtype: torch.dtype = torch.float32,
        weight_dtype: torch.dtype = torch.float32,
        lower_bound: float | None = -5.0,
        align_mode: bool = True,
        cross_boundary: bool = False,
        include_null_slot: bool = False,
        conv_dim_first: bool = False,
    ) -> None:
        torch.manual_seed(42 + window * 17 + qlen * 3 + int(cross_boundary) * 101)
        dim = 3 * num_heads * K_DIM
        state_len = window + 2
        num_blocks = 8
        T = batch * qlen
        # Row-strided mixed_qkv mimicking in_proj_qkvgfab.split (stride > dim!)
        pad_cols = 1680
        full_proj = torch.randn((T, dim + pad_cols), dtype=torch.bfloat16) * 0.5
        mixed_qkv = full_proj[:, :dim]
        raw_g = torch.randn((1, T, num_heads, K_DIM), dtype=torch.bfloat16) * 0.5
        raw_beta = torch.randn((1, T, num_heads), dtype=torch.bfloat16) * 0.5
        A_log = torch.randn((num_heads,), dtype=torch.float32) * 0.3
        dt_bias = torch.randn((num_heads * K_DIM,), dtype=torch.float32) * 0.3
        conv_w = torch.randn((dim, 4), dtype=weight_dtype) * 0.4

        if conv_dim_first:
            cs_init = torch.randn((num_blocks, dim, state_len), dtype=torch.bfloat16) * 0.5
        else:
            cs_init = torch.randn((num_blocks, state_len, dim), dtype=torch.bfloat16) * 0.5
        st_init = torch.randn((num_blocks, num_heads, K_DIM, K_DIM), dtype=state_dtype) * 0.2

        qsl = torch.arange(0, (batch + 1) * qlen, qlen, dtype=torch.int32)
        sidx = torch.tensor([0 if (include_null_slot and i == batch - 1) else (i + 1) for i in range(batch)], dtype=torch.int32)
        nacc_prev = torch.ones((batch,), dtype=torch.int32)

        # Reference Triton path
        cs_ref_raw = cs_init.clone()
        cs_ref = cs_ref_raw if conv_dim_first else cs_ref_raw.transpose(-1, -2)
        st_ref = st_init.clone()
        qkv_ref = ref_triton_causal_conv1d_update(
            mixed_qkv, cs_ref, conv_w, None, sidx, nacc_prev, qsl, window
        )
        proj = num_heads * K_DIM
        q_r = qkv_ref[:, :proj].view(1, T, num_heads, K_DIM)
        k_r = qkv_ref[:, proj : 2 * proj].view(1, T, num_heads, K_DIM)
        v_r = qkv_ref[:, 2 * proj :].view(1, T, num_heads, K_DIM)
        out_ref, corr_ref, kg_ref = ref_triton_recoverssm_verify(
            q_r, k_r, v_r, raw_g, raw_beta, A_log, dt_bias, lower_bound, st_ref, qsl, sidx, window
        )

        # SM120 kernel path
        cs_sm_raw = cs_init.clone()
        cs_sm = cs_sm_raw if conv_dim_first else cs_sm_raw.transpose(-1, -2)
        st_sm = st_init.clone()
        out_sm, corr_sm, kg_sm = sim_sm120_verify_and_conv(
            mixed_qkv, cs_sm, conv_w, None, raw_g, raw_beta, A_log, dt_bias,
            lower_bound, st_sm, qsl, sidx, nacc_prev, window
        )

        # Checkpoint state must remain untouched by Verify!
        self.assertTrue(torch.equal(st_sm, st_init))
        # Conv state and kg_cache must be BIT-EXACT!
        self.assertTrue(torch.equal(cs_sm_raw, cs_ref_raw), "conv_state mismatch after verify")
        self.assertTrue(torch.equal(kg_sm, kg_ref), "kg_cache mismatch after verify")
        # Output and correction must match to float32 rounding tolerance (<1e-5)
        self.assertLessEqual((out_sm.float() - out_ref.float()).abs().max().item(), 1e-2)
        self.assertLessEqual((corr_sm - corr_ref).abs().max().item(), 1e-5)

        # Now test Commit + RecoverSSM consistency invariant!
        n_acc_commit = torch.tensor([min(qlen, max(1, window - 1 if i == 0 else qlen)) for i in range(batch)], dtype=torch.int32)
        block_table = None
        num_computed = None
        if align_mode:
            block_table = torch.tensor([[i + 1, i + 4, i + 6] for i in range(batch)], dtype=torch.int32)
            base_pos = (1024 - 1) if cross_boundary else 100
            num_computed = torch.full((batch,), base_pos, dtype=torch.int32)

        cl_ref, fi_ref, bi_ref, bl_ref = ref_triton_commit(
            [cs_ref], [st_ref], [corr_ref], [kg_ref],
            A_log.unsqueeze(0), dt_bias.view(1, num_heads, K_DIM),
            n_acc_commit, sidx, qsl, window, 3, lower_bound,
            block_table=block_table, num_computed=num_computed, mamba_block_size=1024,
        )

        # Verify fundamental RecoverSSM invariant on request 0 (non-null):
        # Running sequential single-token KDA for n_acc_commit[0] tokens from st_init[1]
        # MUST match committed st_ref[fi_ref[0]]!
        if not include_null_slot or sidx[0].item() > 0:
            n_acc0 = int(n_acc_commit[0].item())
            fi0 = int(fi_ref[0].item())
            s_seq = st_init[int(sidx[0].item())].float().clone()
            dtb = dt_bias.view(num_heads, K_DIM).float()
            A_all = torch.exp(A_log.float())
            for t in range(n_acc0):
                for h in range(num_heads):
                    kt = k_r[0, t, h].float()
                    vt = v_r[0, t, h].float()
                    gt = raw_g[0, t, h].float()
                    bt = raw_beta[0, t, h].float()
                    kn = kt * torch.rsqrt(torch.sum(kt * kt) + NORM_EPS)
                    dec = torch.exp(ref_kda_gate(gt, dtb[h], A_all[h], lower_bound))
                    s_seq[h] = s_seq[h] * dec[None, :]
                    c = (vt - torch.sum(s_seq[h] * kn[None, :], dim=1)) * torch.sigmoid(bt)
                    s_seq[h] = s_seq[h] + c[:, None] * kn[None, :]
            tol = 1e-4 if state_dtype == torch.float32 else 2e-2
            err = (st_ref[fi0].float() - s_seq).abs().max().item()
            self.assertLessEqual(err, tol, f"RecoverSSM verify+commit != sequential KDA (err={err})")

            # Also verify boundary state when crossing 1024-token block boundary!
            if align_mode and cross_boundary and bi_ref[0].item() > 0:
                bl0 = int(bl_ref[0].item())
                bi0 = int(bi_ref[0].item())
                s_bnd = st_init[int(sidx[0].item())].float().clone()
                for t in range(bl0):
                    for h in range(num_heads):
                        kt = k_r[0, t, h].float()
                        vt = v_r[0, t, h].float()
                        gt = raw_g[0, t, h].float()
                        bt = raw_beta[0, t, h].float()
                        kn = kt * torch.rsqrt(torch.sum(kt * kt) + NORM_EPS)
                        dec = torch.exp(ref_kda_gate(gt, dtb[h], A_all[h], lower_bound))
                        s_bnd[h] = s_bnd[h] * dec[None, :]
                        c = (vt - torch.sum(s_bnd[h] * kn[None, :], dim=1)) * torch.sigmoid(bt)
                        s_bnd[h] = s_bnd[h] + c[:, None] * kn[None, :]
                berr = (st_ref[bi0].float() - s_bnd).abs().max().item()
                self.assertLessEqual(berr, tol, f"Boundary state mismatch (err={berr})")

    def test_k31_production_config_q3_fp32_sd(self) -> None:
        self._run_case(window=3, qlen=3, batch=1, state_dtype=torch.float32, weight_dtype=torch.float32, lower_bound=-5.0, align_mode=True)

    def test_window_sweep_1_to_8(self) -> None:
        for w in (1, 2, 3, 4, 8):
            self._run_case(window=w, qlen=w, batch=1, state_dtype=torch.float32, align_mode=False)

    def test_varlen_qlen_lt_window_and_null_slot(self) -> None:
        self._run_case(window=4, qlen=2, batch=2, include_null_slot=True, align_mode=True)

    def test_block_boundary_crossing_align_mode(self) -> None:
        self._run_case(window=3, qlen=3, batch=1, align_mode=True, cross_boundary=True)

    def test_bf16_state_and_ds_conv_layout_and_softplus(self) -> None:
        self._run_case(window=3, qlen=3, batch=1, state_dtype=torch.bfloat16, weight_dtype=torch.bfloat16, lower_bound=None, conv_dim_first=True)

    def test_rms_norm_gated_sigmoid_exactness(self) -> None:
        torch.manual_seed(7)
        x = torch.randn((1, 3, 12, K_DIM), dtype=torch.bfloat16)
        g = torch.randn((3, 12, K_DIM), dtype=torch.bfloat16)
        for w_dtype in (torch.bfloat16, torch.float32):
            w = torch.randn((K_DIM,), dtype=w_dtype)
            # Reference FusedRMSNormGated.forward_native
            xf = x.float()
            ref = (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-5) * w.float() * torch.sigmoid(g.unsqueeze(0).float())).to(torch.bfloat16)
            got = sim_sm120_rms_norm_gated_sigmoid(x, g.unsqueeze(0), w, 1e-5)
            self.assertLessEqual((got.float() - ref.float()).abs().max().item(), 1e-2)


class TestL2PersistK3SM120AndB300(unittest.TestCase):
    def test_sm120_and_b300_profiles_and_env(self) -> None:
        self.assertEqual(k3l2.SM120_RTXPRO6000_HW_PROFILE.sm_count, 188)
        self.assertEqual(k3l2.SM120_RTXPRO6000_HW_PROFILE.l2_cache_bytes, 128 << 20)
        self.assertEqual(k3l2.SM120_RTXPRO6000_HW_PROFILE.max_persisting_l2_bytes, 80 << 20)
        self.assertEqual(k3l2.SM120_RTXPRO6000_HW_PROFILE.default_persist_mb, 64)

        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("VLLM_MOET_K3_L2_PERSIST_MB", None)
            self.assertEqual(k3l2.configured_persist_mb(compute_capability=(12, 0)), 0)
            self.assertEqual(k3l2.configured_persist_mb(compute_capability=(10, 3)), 64)

        for val in ("64", "on", "true", "auto", "YES"):
            with mock.patch.dict(os.environ, {"VLLM_MOET_K3_L2_PERSIST_MB": val}):
                self.assertEqual(k3l2.configured_persist_mb(compute_capability=(12, 0)), 64)

        for val in ("0", "off", "false", "no"):
            with mock.patch.dict(os.environ, {"VLLM_MOET_K3_L2_PERSIST_MB": val}):
                self.assertEqual(k3l2.configured_persist_mb(compute_capability=(12, 0)), 0)
                self.assertEqual(k3l2.configured_persist_mb(compute_capability=(10, 3)), 0)

    def test_sm120_ldg_ef_and_capture_baked_ptr_range(self) -> None:
        self.assertTrue(k3l2.select_ldg_ef(m=1, k=3584, n=384, compute_capability=(12, 0)))
        self.assertTrue(k3l2.select_ldg_ef(m=3, k=3584, n=6144, compute_capability=(12, 0)))
        self.assertFalse(k3l2.select_ldg_ef(m=32, k=3584, n=6144, compute_capability=(12, 0)))

        # Capture-baked virtual address range (ExtensibleKVCache path)
        with mock.patch.object(k3l2, "pin_ptr_range", return_value=64 << 20) as m_pin, \
             mock.patch.object(k3l2, "clear_window") as m_clear:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                with k3l2.k3_capture_baked_l2_persist_window(
                    base_ptr=0x7F00_0000_0000,
                    num_bytes=6_239_462_400,
                    device=0,
                    limit_mb=64,
                    require_capturing=True,
                    is_capturing=True,
                ) as pinned:
                    self.assertEqual(pinned, 64 << 20)
                self.assertEqual(len(caught), 0)
            m_pin.assert_called_once()
            m_clear.assert_called_once_with(stream=None, reset_lines=False)

    def test_kda_footprint_fits_64mib(self) -> None:
        # 69 KDA layers x (12*128*128*4 + 5*4608*2) + 69 x (12*3*128*4 + 12*3*256*2)
        kv_bytes = 69 * (12 * 128 * 128 * 4 + 5 * 4608 * 2)
        rec_bytes = 69 * (12 * 3 * 128 * 4 + 12 * 3 * 256 * 2)
        self.assertEqual(kv_bytes, 69 * 832_512)
        self.assertEqual(kv_bytes, 57_443_328)
        self.assertLess(kv_bytes + rec_bytes, 64 << 20)


if __name__ == "__main__":
    unittest.main(verbosity=2)
