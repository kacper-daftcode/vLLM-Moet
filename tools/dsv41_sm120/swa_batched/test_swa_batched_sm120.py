"""1-GPU bit-exact unit tests for r33-max2 Opts #2, #3A, #3B, #3C, #7, #8, #9, #10, #11."""
import os
import subprocess
import sys
import types
import torch

dev = torch.device("cuda:0")
torch.cuda.set_device(0)

# --- Opt #2: GEMV Server Table bit-exactness ---
os.environ["VLLM_MOET_GEMV_V3_SERVER_TABLE"] = "1"
sys.path.insert(0, "/opt/vllm-moet/dsv41_sm120/sm120_gemv")
from mxfp8_gemv_sm120 import mxfp8_gemv
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import mxfp8_e4m3_quantize

for name, N, K in [("sh_w13", 1152, 5120), ("q_b", 8192, 1280), ("qkv_a", 1792, 5120)]:
    a_q, a_s = mxfp8_e4m3_quantize(torch.randn(8, K, dtype=torch.bfloat16, device=dev), is_sf_swizzled_layout=True)
    w_q, w_s = mxfp8_e4m3_quantize(torch.randn(N, K, dtype=torch.bfloat16, device=dev), is_sf_swizzled_layout=True)
    y_srv = mxfp8_gemv(a_q, a_s, w_q, w_s)
    torch.save((a_q.cpu(), a_s.cpu(), w_q.cpu(), w_s.cpu(), y_srv.cpu()), f"/tmp/gemv_chk_{name}.pt")

code = """
import sys, torch
sys.path.insert(0, "/opt/vllm-moet/dsv41_sm120/sm120_gemv")
from mxfp8_gemv_sm120 import mxfp8_gemv
for name in ("sh_w13", "q_b", "qkv_a"):
    a_q, a_s, w_q, w_s, y_srv = torch.load(f"/tmp/gemv_chk_{name}.pt")
    y_ref = mxfp8_gemv(a_q.cuda(), a_s.cuda(), w_q.cuda(), w_s.cuda()).cpu()
    assert torch.equal(y_srv, y_ref), f"{name} mismatch!"
print("OPT #2 GEMV SERVER TABLE: 3/3 SHAPES 100% BIT-EXACT PASS!")
"""
env = os.environ.copy()
env["VLLM_MOET_GEMV_V3_SERVER_TABLE"] = "0"
r = subprocess.run([sys.executable, "-c", code], env=env, check=True, capture_output=True, text=True)
print(r.stdout.strip())

# --- Opt #3A: prepare_pos_seq_lens_and_combine ---
from vllm.v1.worker.gpu.input_batch import (
    combine_sampled_and_draft_tokens,
    prepare_pos_seq_lens,
    prepare_pos_seq_lens_and_combine,
)

num_reqs, max_reqs, K = 4, 16, 7
idx_mapping = torch.tensor([2, 5, 0, 7], dtype=torch.int32, device=dev)
qsl = torch.tensor([0, 8, 16, 24, 32], dtype=torch.int32, device=dev)
nct = torch.randint(20, 200, (max_reqs,), dtype=torch.int32, device=dev)
prefill_len = torch.randint(5, 19, (max_reqs,), dtype=torch.int32, device=dev)
last_tok = torch.randint(10, 50000, (max_reqs,), dtype=torch.int32, device=dev)
draft_tok = torch.randint(10, 50000, (max_reqs, K), dtype=torch.int32, device=dev)
cu_num_logits = torch.tensor([0, 8, 16, 24, 32], dtype=torch.int32, device=dev)

pos1 = torch.zeros(32, dtype=torch.int32, device=dev)
sl1 = torch.zeros(max_reqs, dtype=torch.int32, device=dev)
ids1 = torch.zeros(32, dtype=torch.int32, device=dev)
pos2, sl2, ids2 = pos1.clone(), sl1.clone(), ids1.clone()
prepare_pos_seq_lens(idx_mapping, qsl, nct, pos1, sl1)
li1 = combine_sampled_and_draft_tokens(ids1, idx_mapping, last_tok, qsl, sl1[:num_reqs], prefill_len, draft_tok, cu_num_logits, 32, 1)
li2 = prepare_pos_seq_lens_and_combine(idx_mapping, qsl, nct, pos2, sl2, ids2, last_tok, prefill_len, draft_tok, cu_num_logits, 32, 1)
assert torch.equal(pos1, pos2) and torch.equal(sl1, sl2) and torch.equal(ids1, ids2) and torch.equal(li1, li2)
print("OPT #3A FUSED PREP: 100% BIT-EXACT PASS!")

# --- Opt #3B: fused rejection_sample ---
from vllm.v1.worker.gpu.spec_decode.rejection_sampler import get_num_sampled_and_rejected
from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import rejection_sample

V = 129280
for temp_v in (0.0, 0.7):
    t_logits = torch.randn(num_reqs * (K + 1), V, dtype=torch.bfloat16, device=dev)
    d_logits = torch.randn(max_reqs, K, V, dtype=torch.bfloat16, device=dev)
    d_samp = torch.randint(0, V, (num_reqs * (K + 1),), dtype=torch.int32, device=dev)
    pos_r = torch.randint(30, 500, (num_reqs * (K + 1),), dtype=torch.int32, device=dev)
    exp_idx = idx_mapping.repeat_interleave(K + 1)
    exp_lp = torch.arange(K + 1, dtype=torch.int32, device=dev).repeat(num_reqs)
    temp_t = torch.full((max_reqs,), temp_v, dtype=torch.float32, device=dev)
    seeds_t = torch.arange(100, 100 + max_reqs, dtype=torch.int64, device=dev)
    seq_lens_r = sl1[:num_reqs]

    s_ref, ns_ref = rejection_sample(
        t_logits, d_logits, d_samp, cu_num_logits, pos_r, idx_mapping, exp_idx, exp_lp,
        temp_t, seeds_t, K, None, use_fp64=False, use_block_verification=True, fuse_insert=False,
    )
    nsf_ref, nr_ref = get_num_sampled_and_rejected(ns_ref, seq_lens_r, cu_num_logits, idx_mapping, prefill_len)
    s_fus, ns_fus, nsf_fus, nr_fus = rejection_sample(
        t_logits, d_logits, d_samp, cu_num_logits, pos_r, idx_mapping, exp_idx, exp_lp,
        temp_t, seeds_t, K, None, use_fp64=False, use_block_verification=True,
        fuse_insert=True, seq_lens=seq_lens_r, prefill_len=prefill_len,
    )
    assert torch.equal(ns_ref, ns_fus) and torch.equal(nsf_ref, nsf_fus) and torch.equal(nr_ref, nr_fus)
    for _r in range(num_reqs):
        _n = int(nsf_ref[_r].item())
        assert torch.equal(s_ref[_r, :_n], s_fus[_r, :_n])
print("OPT #3B FUSED REJECTION SAMPLER: 100% BIT-EXACT PASS!")

# --- Opt #3C, #10, #11A: Batched SWA decode, SWA draft (+FI lens), and Compressor ring slot mapping ---
sys.path.insert(0, "/opt/vllm-moet/dsv41_sm120/swa_batched")
import swa_decode_batched_sm120 as swab
from vllm.v1.attention.backends.mla.sparse_swa import _moet_swa_decode_build_kernel, _moet_swa_draft_build_kernel
from vllm.models.deepseek_v41.compressor import _ring_slot_mapping_kernel

# 3C: target 8x SWA decode
T = 8
tok_to_req = torch.zeros(T, dtype=torch.int32, device=dev)
qsl1 = torch.tensor([0, T], dtype=torch.int32, device=dev)
sl_one = torch.tensor([1500], dtype=torch.int32, device=dev)
rs = torch.tensor([-1], dtype=torch.int32, device=dev)
items_ref, items_bat = [], []
for _ in range(8):
    sm_t = torch.randint(-1, 5000, (16,), dtype=torch.int64, device=dev)
    bt = torch.randint(0, 200, (4, 128), dtype=torch.int32, device=dev)
    iv1, iv2 = torch.zeros(16, dtype=torch.bool, device=dev), torch.zeros(16, dtype=torch.bool, device=dev)
    si1, si2 = torch.zeros(16, 128, dtype=torch.int32, device=dev), torch.zeros(16, 128, dtype=torch.int32, device=dev)
    sl_o1, sl_o2 = torch.full((16,), 99, dtype=torch.int32, device=dev), torch.full((16,), 99, dtype=torch.int32, device=dev)
    items_ref.append((sm_t, iv1, si1, sl_o1, bt, rs, 128, 128, 32))
    items_bat.append((sm_t, iv2, si2, sl_o2, bt, rs, 128, 128, 32))
for sm_t, iv, si, sl_o, bt, r_s, ws, iw, bs in items_ref:
    _moet_swa_decode_build_kernel[(T + 1,)](sm_t, iv, si, si.stride(0), sl_o, ws, iw, qsl1, sl_one, tok_to_req, bt, bt.stride(0), bs, r_s, T, 16, 16, TILE=1024, TRITON_BLOCK_SIZE=1024)
swab.run_batched(items_bat, qsl1, sl_one, tok_to_req, T, 16, 16)
torch.cuda.synchronize()
for g in range(8):
    assert torch.equal(items_ref[g][1], items_bat[g][1]) and torch.equal(items_ref[g][2], items_bat[g][2]) and torch.equal(items_ref[g][3], items_bat[g][3])
print("OPT #3C BATCHED 8x TARGET SWA DECODE: 100% BIT-EXACT PASS!")

# 10: drafter 3x non-causal SWA + FlashInfer lens (including CUDA-graph capture safety!)
qsl_d = torch.tensor([0, 8, 16], dtype=torch.int32, device=dev)
seq_d = torch.tensor([900, 140], dtype=torch.int32, device=dev)
d_ref, d_bat = [], []
for _ in range(3):
    sm_t = torch.randint(-1, 5000, (32,), dtype=torch.int64, device=dev)
    bt = torch.randint(0, 200, (4, 128), dtype=torch.int32, device=dev)
    iv1, iv2 = torch.zeros(32, dtype=torch.bool, device=dev), torch.zeros(32, dtype=torch.bool, device=dev)
    t2r1, t2r2 = torch.zeros(32, dtype=torch.int32, device=dev), torch.zeros(32, dtype=torch.int32, device=dev)
    si1, si2 = torch.zeros(32, 160, dtype=torch.int32, device=dev), torch.zeros(32, 160, dtype=torch.int32, device=dev)
    sl1_d, sl2_d = torch.zeros(32, dtype=torch.int32, device=dev), torch.zeros(32, dtype=torch.int32, device=dev)
    fit1, fit2 = torch.zeros(16, dtype=torch.int32, device=dev), torch.zeros(16, dtype=torch.int32, device=dev)
    fis1, fis2 = torch.zeros(16, dtype=torch.int32, device=dev), torch.zeros(16, dtype=torch.int32, device=dev)
    d_ref.append((sm_t, iv1, t2r1, si1, sl1_d, bt, fit1, fis1, 128, 160, 32))
    d_bat.append((sm_t, iv2, t2r2, si2, sl2_d, bt, fit2, fis2, 128, 160, 32))
for sm_t, iv, t2r, si, sl_o, bt, fit, fis, ws, iw, bs in d_ref:
    _moet_swa_draft_build_kernel[(16 + 1,)](sm_t, iv, t2r, si, si.stride(0), sl_o, ws, iw, qsl_d, seq_d, bt, bt.stride(0), bs, 2, 16, 32, TILE=1024, TRITON_BLOCK_SIZE=1024)
    torch.clamp(sl_o[:16], min=ws, out=fit)
    torch.index_select(seq_d, 0, t2r[:16], out=fis)
# Capture + replay inside a CUDA graph on FIRST call to verify zero-alloc capture safety!
s_cg = torch.cuda.Stream()
with torch.cuda.stream(s_cg):
    swab.run_draft_batched(d_bat, qsl_d, seq_d, 2, 16, 32)
torch.cuda.synchronize()
cg = torch.cuda.CUDAGraph()
with torch.cuda.graph(cg, stream=s_cg):
    swab.run_draft_batched(d_bat, qsl_d, seq_d, 2, 16, 32)
cg.replay()
torch.cuda.synchronize()
for g in range(3):
    for k_idx in (1, 2, 3, 4, 6, 7):
        assert torch.equal(d_ref[g][k_idx], d_bat[g][k_idx]), f"draft group {g} field {k_idx} mismatch"
print("OPT #10 BATCHED 3x DRAFTER SWA + FI LENS (CUDAGRAPH SAFE): 100% BIT-EXACT PASS!")

# 11A: 3x compressor ring_slot_mapping
pos_r = torch.randint(0, 10000, (32,), dtype=torch.int32, device=dev)
t2r_r = torch.randint(0, 4, (32,), dtype=torch.int32, device=dev)
r_ref, r_bat = [], []
for cap in (64, 64, 64):
    bt = torch.randint(0, 50, (4, 8), dtype=torch.int32, device=dev)
    sm1, sm2 = torch.zeros(32, dtype=torch.int64, device=dev), torch.zeros(32, dtype=torch.int64, device=dev)
    r_ref.append((sm1, bt, cap))
    r_bat.append((sm2, bt, cap))
for sm1, bt, cap in r_ref:
    _ring_slot_mapping_kernel[(1,)](sm1, bt, bt.stride(0), t2r_r, pos_r, 12, 32, CAPACITY=cap, BLOCK=256)
swab.run_ring_batched(r_bat, t2r_r, pos_r, 12, 32)
torch.cuda.synchronize()
for g in range(3):
    assert torch.equal(r_ref[g][0], r_bat[g][0]), f"ring group {g} mismatch"
print("OPT #11A BATCHED 3x COMPRESSOR RING SLOT MAPPING: 100% BIT-EXACT PASS!")

# 11B: Fused uniform decode prep in indexer.py
from vllm.v1.attention.backends.mla.indexer import (
    PrepareUniformDecodeKernel,
    _moet_prepare_uniform_decode_fused_kernel,
)
seq_u = torch.tensor([100, 250, 0], dtype=torch.int32, device=dev)
bt_u = torch.randint(1, 500, (3, 128), dtype=torch.int32, device=dev)
dsl1 = torch.full((64,), 77, dtype=torch.int32, device=dev)
dsl2 = dsl1.clone()
ebt1 = torch.zeros((64, 128), dtype=torch.int32, device=dev)
ebt2 = ebt1.clone()
dl1 = torch.zeros((64,), dtype=torch.int32, device=dev)
dl2 = dl1.clone()
PrepareUniformDecodeKernel.kernel[(24,)](seq_u, dsl1, bt_u, bt_u.stride(0), ebt1, ebt1.stride(0), dl1, 8, BLOCK_SIZE=1024)
dsl1[24:] = 0
dsl1[:24] //= 2
_moet_prepare_uniform_decode_fused_kernel[(24 + 1,)](seq_u, dsl2, bt_u, bt_u.stride(0), ebt2, ebt2.stride(0), dl2, 24, 64, 8, 2, BLOCK_SIZE=1024)
torch.cuda.synchronize()
assert torch.equal(dsl1, dsl2) and torch.equal(ebt1, ebt2) and torch.equal(dl1, dl2)
print("OPT #11B FUSED UNIFORM DECODE PREP (TAIL-ZERO + COMPRESS_RATIO): 100% BIT-EXACT PASS!")

# --- Opt #7: Bounded apply_candidate_mask ---
from vllm.model_executor.kernels.attention.dsa import candidate_blocks as cb

rows, width, bs, ck = 8, 65536, 64, 32
logits_base = torch.randn(rows, width, dtype=torch.float32, device=dev)
row_ke = torch.tensor([512, 1024, 1500, 2048, 3000, 4096, 8000, 65536], dtype=torch.int32, device=dev)
row_ks = torch.tensor([0, 64, 128, 0, 200, 0, 500, 100], dtype=torch.int32, device=dev)
cands = torch.randint(-1, 200, (rows, ck), dtype=torch.int32, device=dev)
for ks in (None, row_ks):
    l_ref = logits_base.clone()
    l_bnd = logits_base.clone()
    cb._MOET_CANDIDATE_MASK_BOUNDED = False
    cb.apply_candidate_mask(l_ref, ks, row_ke, cands, bs)
    cb._MOET_CANDIDATE_MASK_BOUNDED = True
    cb.apply_candidate_mask(l_bnd, ks, row_ke, cands, bs)
    torch.cuda.synchronize()
    for r_i in range(rows):
        ce = min(int(row_ke[r_i].item()), width)
        assert torch.equal(l_ref[r_i, :ce], l_bnd[r_i, :ce]), f"candidate mask mismatch row={r_i} ks={ks is not None}"
print("OPT #7 BOUNDED CANDIDATE MASK (ks=None & ks!=None): 100% BIT-EXACT PASS!")

# --- Opt #8: Drafter WKV-only fused MXFP8 GEMV slice ---
q_rank, wkv_rows, K_dim = 1280, 512, 5120
main_x = torch.randn(8, K_dim, dtype=torch.bfloat16, device=dev)
aq, asf = mxfp8_e4m3_quantize(main_x, is_sf_swizzled_layout=True)
ws_list, w_list, refs = [], [], []
for _ in range(3):
    w_bf16 = torch.randn(q_rank + wkv_rows, K_dim, dtype=torch.bfloat16, device=dev)
    w_q, w_s = mxfp8_e4m3_quantize(w_bf16, is_sf_swizzled_layout=True)
    y_full = mxfp8_gemv(aq, asf, w_q, w_s)
    refs.append(y_full[:, q_rank:])
    tb = w_s.numel() // ((q_rank + wkv_rows) // 128)
    w_list.append(w_q[q_rank:])
    ws_list.append(w_s[(q_rank // 128) * tb :])
w_cat = torch.cat(w_list, dim=0).contiguous()
ws_cat = torch.cat(ws_list, dim=0).contiguous()
y_cat = mxfp8_gemv(aq, asf, w_cat, ws_cat)
for i in range(3):
    assert torch.equal(refs[i], y_cat[:, i * wkv_rows : (i + 1) * wkv_rows]), f"wkv layer {i} mismatch!"
print("OPT #8 DRAFTER WKV-ONLY FUSED MXFP8 GEMV (3x512=1536): 100% BIT-EXACT PASS!")

# --- Opt #9: Parallel padding in _moet_prepare_dflash_inputs_groups_kernel ---
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import (
    _moet_prepare_dflash_inputs_groups_kernel,
    PAD_SLOT_ID,
)
max_reqs_d, max_tok_d, n_q, n_sp = 16, 8192, 8, 7
for n_reqs_d in (1, 3):
    def run_dflash_prep(par_pad: bool):
        out_ids = torch.full((max_tok_d,), 99, dtype=torch.int32, device=dev)
        out_qpos = torch.full((max_tok_d,), 99, dtype=torch.int32, device=dev)
        out_pad = torch.zeros((max_tok_d,), dtype=torch.bool, device=dev)
        out_qsl = torch.zeros((max_reqs_d + 1,), dtype=torch.int32, device=dev)
        out_seq = torch.zeros((max_reqs_d,), dtype=torch.int32, device=dev)
        out_cpos = torch.zeros((max_tok_d,), dtype=torch.int32, device=dev)
        out_si = torch.full((max_reqs_d * n_sp,), 99, dtype=torch.int32, device=dev)
        out_sp = torch.full((max_reqs_d * n_sp,), 99, dtype=torch.int32, device=dev)
        out_sim = torch.full((max_reqs_d * n_sp,), 99, dtype=torch.int64, device=dev)
        out_tmp = torch.zeros((max_reqs_d,), dtype=torch.float32, device=dev)
        out_sd = torch.zeros((max_reqs_d,), dtype=torch.int64, device=dev)
        qsms = [torch.full((max_tok_d,), 99, dtype=torch.int64, device=dev) for _ in range(3)]
        csms = [torch.full((max_tok_d,), 99, dtype=torch.int64, device=dev) for _ in range(3)]
        bts = [torch.arange(1, 257, dtype=torch.int32, device=dev).view(4, 64).contiguous() for _ in range(3)]
        t_pos = torch.arange(100, 100 + n_reqs_d * 8, dtype=torch.int32, device=dev)
        t_qsl = torch.arange(0, (n_reqs_d + 1) * 8, 8, dtype=torch.int32, device=dev)
        im = torch.arange(n_reqs_d, dtype=torch.int32, device=dev)
        ls = torch.arange(500, 500 + max_reqs_d, dtype=torch.int32, device=dev)
        np_t = torch.arange(600, 600 + max_reqs_d, dtype=torch.int32, device=dev)
        ns = torch.full((n_reqs_d,), 5, dtype=torch.int32, device=dev)
        nr = torch.full((n_reqs_d,), 3, dtype=torch.int32, device=dev)
        itmp = torch.zeros((max_reqs_d,), dtype=torch.float32, device=dev)
        isd = torch.arange(1, 1 + max_reqs_d, dtype=torch.int64, device=dev)
        per_g = []
        for g in range(3):
            per_g.extend([qsms[g], csms[g], bts[g], bts[g].stride(0), 32])
        pad_ctas = (max(0, max_tok_d - n_reqs_d * n_q) + 1023) // 1024 if par_pad else 0
        _moet_prepare_dflash_inputs_groups_kernel[(n_reqs_d + pad_ctas, 1)](
            out_ids, out_qpos, out_pad, out_qsl, out_seq, out_cpos,
            out_si, out_sp, out_sim, out_tmp, out_sd,
            *per_g,
            t_pos, t_qsl, im, ls, np_t, ns, nr, itmp, isd,
            128000, n_q, n_sp, max_reqs_d, max_tok_d, 65536, 0, n_reqs_d,
            NUM_GROUPS=3, SAMPLE_FROM_ANCHOR=True, PAD_SLOT_ID=PAD_SLOT_ID,
            CP_SIZE=1, CP_INTERLEAVE=1, BLOCK_SIZE=16, PAD_BLOCK=1024, PAR_PAD=par_pad,
        )
        torch.cuda.synchronize()
        return (out_ids, out_qpos, out_pad, out_qsl, out_seq, out_cpos, out_si, out_sp, out_sim, out_tmp, out_sd, *qsms, *csms)
    r0 = run_dflash_prep(False)
    r1 = run_dflash_prep(True)
    for j, (a, b) in enumerate(zip(r0, r1)):
        assert torch.equal(a, b), f"dflash prep par_pad mismatch n_reqs={n_reqs_d} field={j}"
print("OPT #9 PARALLEL PAD IN _moet_prepare_dflash_inputs_groups_kernel: 100% BIT-EXACT PASS!")
print("\nALL 1-GPU UNIT TESTS PASSED 100% BIT-EXACT!")
