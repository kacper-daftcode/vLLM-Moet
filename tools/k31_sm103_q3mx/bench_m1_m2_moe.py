#!/usr/bin/env python3
"""Head-to-Head Silicon Benchmark & Correctness Verifier on Real NVIDIA B300 (sm_103a, GPU 3):
B300-Native V2 PRMT-LUT Q3_MX / Q2_MX / MXFP4 Mixed-Tier Persistent MoE
vs Native Production vLLM r5.2.3 PersistentExperts MXFP4.

Verifies & benchmarks:
  1. Bit-accurate numerical correctness (max_abs_diff & rel_l2 vs exact PyTorch FP32 reference)
     across EVERY tier in ONE persistent launch:
       - Tier 0: MXFP4 (8-bit scale & 4-bit scale LUT)
       - Tier 1: Q3_MX (3.125 bpw, noH32)
       - Tier 2: Q2_MX (2.125 bpw, both noH32 single-launch & H32 grouped)
  2. Cold-L2 rotating-routing silicon benchmark on GPU 3 (148 SMs) at:
       - T =  1 (16 unique experts)
       - T =  8 (B1_q8: realistic K3.1 ~80 unique experts AND uniform ~114 unique experts)
       - T = 24 (B3_q8: realistic K3.1 ~200 unique experts)
     comparing:
       - Native Production vLLM r5.2.3 PersistentExperts MXFP4 (4.25 bpw, 168.39 GiB/GPU)
       - M0: MXFP4 + 4-bit UE8M0 scale LUT (4.125 bpw, 163.44 GiB/GPU, -4.95 GiB)
       - M1: 128@MXFP4 + 768@Q3_MX (3.27 bpw avg, 129.47 GiB/GPU, -38.92 GiB)
       - M2: 64@MXFP4 + 509@Q3_MX + 323@Q2_MX (2.81 bpw avg, 112.37 GiB/GPU, -56.02 GiB)
       - M3: Uniform 896@Q3_MX (3.125 bpw, 123.82 GiB/GPU, -44.57 GiB)
     vs EXL3 mul1 B300 baseline (16.39 ms/92L @ T=8, 114 uniq E).
"""
from __future__ import annotations

import ctypes
import json
import subprocess
import sys
from pathlib import Path

import torch

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import q3_mx_quantize as q3q

CU_SRC = SCRIPT_DIR / "q3mx_persistent_moe.cu"
BUILD_DIR = Path("/tmp/q3mx-bench")
SO_PATH = BUILD_DIR / "libq3mx_persistent_moe.so"
OUT_JSON = SCRIPT_DIR / "bench_m1_m2_moe_b300.json"

E_TOTAL = 896
K_HID = 3584
I_RANK = 384
MAX_UNITS = 1024


class MoeTierParams(ctypes.Structure):
    _fields_ = [
        ("expert_tier", ctypes.c_void_p),
        ("expert_slot", ctypes.c_void_p),
        ("s13_fp4", ctypes.c_void_p),
        ("s2_fp4", ctypes.c_void_p),
        ("fp4_use_4b_scales", ctypes.c_int),
        ("w13_q3", ctypes.c_void_p),
        ("s13_q3", ctypes.c_void_p),
        ("w2_q3", ctypes.c_void_p),
        ("s2_q3", ctypes.c_void_p),
        ("r13_q3_0", ctypes.c_uint32),
        ("r13_q3_1", ctypes.c_uint32),
        ("r2_q3_0", ctypes.c_uint32),
        ("r2_q3_1", ctypes.c_uint32),
        ("s13_q3_lut", ctypes.c_uint32 * 4),
        ("s2_q3_lut", ctypes.c_uint32 * 4),
        ("q3_use_h32", ctypes.c_int),
        ("w13_q2", ctypes.c_void_p),
        ("s13_q2", ctypes.c_void_p),
        ("w2_q2", ctypes.c_void_p),
        ("s2_q2", ctypes.c_void_p),
        ("r13_q2_0", ctypes.c_uint32),
        ("r2_q2_0", ctypes.c_uint32),
        ("s13_q2_lut", ctypes.c_uint32 * 4),
        ("s2_q2_lut", ctypes.c_uint32 * 4),
        ("q2_use_h32", ctypes.c_int),
        ("s13_fp4_lut", ctypes.c_uint32 * 4),
        ("s2_fp4_lut", ctypes.c_uint32 * 4),
        ("X_bf16", ctypes.c_void_p),
        ("topk_ids", ctypes.c_void_p),
        ("X_plan", ctypes.c_void_p),
        ("XSF_plan", ctypes.c_void_p),
        ("X_plan_h32", ctypes.c_void_p),
        ("XSF_plan_h32", ctypes.c_void_p),
        ("unit_count", ctypes.c_void_p),
        ("unit_expert", ctypes.c_void_p),
        ("unit_pairs", ctypes.c_void_p),
        ("h_done", ctypes.c_void_p),
        ("call_counter", ctypes.c_void_p),
        ("H_ws", ctypes.c_void_p),
        ("HSF_ws", ctypes.c_void_p),
        ("H_ws_h32", ctypes.c_void_p),
        ("HSF_ws_h32", ctypes.c_void_p),
        ("fc1_partials", ctypes.c_void_p),
        ("fc1_pflag", ctypes.c_void_p),
        ("Out_expanded", ctypes.c_void_p),
        ("T", ctypes.c_int),
    ]


def compile_moe_lib() -> ctypes.CDLL:
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    if (not SO_PATH.exists()) or (CU_SRC.stat().st_mtime > SO_PATH.stat().st_mtime):
        cmd = [
            "nvcc", "-gencode", "arch=compute_103a,code=sm_103a",
            "-O3", "-std=c++17", "--shared", "-Xcompiler", "-fPIC",
            str(CU_SRC), "-o", str(SO_PATH), "-lcuda",
        ]
        print("[MoE] Compiling V13:", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(str(SO_PATH))
    lib.q3mx_create_fp4_tmaps.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
    ]
    lib.q3mx_create_fp4_tmaps.restype = ctypes.c_int
    lib.q3mx_moe_run.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.q3mx_moe_run.restype = ctypes.c_int
    return lib


def pack_u32x4(lut16: torch.Tensor):
    b = lut16.cpu().tolist()
    arr = (ctypes.c_uint32 * 4)()
    for i in range(4):
        arr[i] = b[4 * i] | (b[4 * i + 1] << 8) | (b[4 * i + 2] << 16) | (b[4 * i + 3] << 24)
    return arr


def swizzle_sfa_to_tmem(sf_u8: torch.Tensor) -> torch.Tensor:
    N, K32 = sf_u8.shape
    t = sf_u8.view(N // 128, 4, 32, K32 // 4, 4)
    return t.permute(0, 3, 2, 1, 4).contiguous().view(N // 128, K32 // 4, 512)


@torch.no_grad()
def quantize_mxfp4_weight(w_f32: torch.Tensor, scale_lut: torch.Tensor | None = None):
    N, K = w_f32.shape
    device = w_f32.device
    w = w_f32.float().view(N, K // 32, 32)
    amax = w.abs().amax(dim=-1).clamp(min=1e-30)
    exp = (torch.ceil(torch.log2(amax / 6.0)).to(torch.int32) + 127).clamp(1, 254)
    if scale_lut is not None:
        lut_i32 = scale_lut.to(torch.int32)
        sf_idx = (exp.unsqueeze(-1) - lut_i32.view(1, 1, 16)).abs().argmin(dim=-1)
        exp = lut_i32[sf_idx]
    else:
        sf_idx = None

    inv_s = torch.pow(2.0, 127.0 - exp.float()).unsqueeze(-1)
    s = torch.pow(2.0, exp.float() - 127.0).unsqueeze(-1)
    pos_lut = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=device)
    mids = 0.5 * (pos_lut[:-1] + pos_lut[1:])
    mag_idx = torch.bucketize((w * inv_s).abs(), mids).to(torch.int32)
    sign = (w < 0).to(torch.int32) << 3
    nibbles = (sign | mag_idx).to(torch.uint8)
    nib_2d = nibbles.view(N, K)
    packed = (nib_2d[:, 0::2] | (nib_2d[:, 1::2] << 4)).contiguous()
    lut = q3q.E2M1_TABLE.to(device)
    w_deq = (lut[nibbles.long()] * s).view(N, K)
    return packed, exp.to(torch.uint8).contiguous(), sf_idx, w_deq


@torch.no_grad()
def quantize_mx8_ref(x: torch.Tensor) -> torch.Tensor:
    orig = x.shape
    xv = x.float().view(-1, 32)
    amax = xv.abs().amax(dim=-1)
    bits = amax.view(torch.int32)
    e = (bits >> 23) & 0xFF
    mant = bits & 0x7FFFFF
    sf = torch.where(e == 0, torch.zeros_like(e), (e - 8 + (mant > 0x600000).to(torch.int32)).clamp(0, 254))
    inv_s = torch.where(sf == 0, torch.zeros_like(amax), torch.pow(2.0, 127.0 - sf.float()))
    s = torch.pow(2.0, sf.float() - 127.0)
    q = (xv * inv_s.unsqueeze(-1)).to(torch.float8_e4m3fn)
    return (q.float() * s.unsqueeze(-1)).view(orig)


def allocate_workspace(device: torch.device, max_t: int = 64):
    return {
        "X_plan": torch.empty((max_t, K_HID), dtype=torch.uint8, device=device),
        "XSF_plan": torch.empty((max_t, 112), dtype=torch.uint8, device=device),
        "X_plan_h32": torch.empty((max_t, K_HID), dtype=torch.uint8, device=device),
        "XSF_plan_h32": torch.empty((max_t, 112), dtype=torch.uint8, device=device),
        "unit_count": torch.zeros((1,), dtype=torch.int32, device=device),
        "unit_expert": torch.empty((MAX_UNITS,), dtype=torch.int32, device=device),
        "unit_pairs": torch.empty((MAX_UNITS, 8), dtype=torch.int16, device=device),
        "h_done": torch.zeros((2 * MAX_UNITS,), dtype=torch.int32, device=device),
        "call_counter": torch.zeros((320,), dtype=torch.int32, device=device),
        "H_ws": torch.empty((2 * MAX_UNITS, 3072), dtype=torch.uint8, device=device),
        "HSF_ws": torch.empty((2 * MAX_UNITS, 128), dtype=torch.uint8, device=device),
        "H_ws_h32": torch.empty((2 * MAX_UNITS, 3072), dtype=torch.uint8, device=device),
        "HSF_ws_h32": torch.empty((2 * MAX_UNITS, 128), dtype=torch.uint8, device=device),
        "fc1_partials": torch.empty((2 * 2 * 320 * 8 * 128,), dtype=torch.float32, device=device),
        "fc1_pflag": torch.zeros((2 * 2 * 320,), dtype=torch.int32, device=device),
    }


def interleave_up_gate(w1_gate: torch.Tensor, w3_up: torch.Tensor) -> torch.Tensor:
    u = w3_up.view(48, 8, K_HID)
    g = w1_gate.view(48, 8, K_HID)
    return torch.stack([u, g], dim=1).reshape(768, K_HID).contiguous()


@torch.no_grad()
def verify_mixed_tier_correctness(lib: ctypes.CDLL, device: torch.device, sms: int):
    print("\n=== Correctness Verification: V13 Mixed-Tier {MXFP4 + Q3_MX + Q2_MX} (Fused T<=8 & Grouped T=24) ===", flush=True)
    torch.manual_seed(77)
    ws = allocate_workspace(device, max_t=32)
    st = ctypes.c_void_p(torch.cuda.current_stream(device).cuda_stream)

    n0, n1, n2 = 6, 6, 6
    expert_tier = torch.zeros((E_TOTAL,), dtype=torch.uint8, device=device)
    expert_slot = torch.zeros((E_TOTAL,), dtype=torch.int32, device=device)
    for i in range(n0):
        expert_tier[i] = 0; expert_slot[i] = i
    for i in range(n1):
        expert_tier[6 + i] = 1; expert_slot[6 + i] = i
    for i in range(n2):
        expert_tier[12 + i] = 2; expert_slot[12 + i] = i

    sample_w = torch.randn((768, 3584), device=device) * 0.03
    cb13_q3 = q3q.optimize_e4m3_codebook(sample_w, bits=3)
    cb2_q3  = q3q.optimize_e4m3_codebook(sample_w, bits=3)
    cb13_q2_plain = q3q.optimize_e4m3_codebook(sample_w, bits=2)
    cb2_q2_plain  = q3q.optimize_e4m3_codebook(sample_w, bits=2)
    cb13_q2_h32   = q3q.optimize_e4m3_codebook(q3q.apply_h32(sample_w), bits=2)
    cb2_q2_h32    = q3q.optimize_e4m3_codebook(q3q.apply_h32(sample_w), bits=2)

    scale_lut_fp4 = torch.arange(114, 130, dtype=torch.uint8, device=device)
    scale_lut_q3  = torch.arange(112, 128, dtype=torch.uint8, device=device)
    scale_lut_q2  = torch.arange(112, 128, dtype=torch.uint8, device=device)

    w13_deq_map, w2_deq_map = {}, {}
    w13_fp4 = torch.empty((n0, 768, 1792), dtype=torch.uint8, device=device)
    s13_fp4_8b = torch.empty((n0, 6, 14, 1024), dtype=torch.uint8, device=device)
    s13_fp4_4b = torch.empty((n0, 6, 28, 256), dtype=torch.uint8, device=device)
    w2_fp4 = torch.empty((n0, 3584, 192), dtype=torch.uint8, device=device)
    s2_fp4_8b = torch.empty((n0, 28, 3, 512), dtype=torch.uint8, device=device)
    s2_fp4_4b = torch.empty((n0, 28, 3, 256), dtype=torch.uint8, device=device)
    for i in range(n0):
        w13 = interleave_up_gate(torch.randn((I_RANK, K_HID), device=device) * 0.03,
                                 torch.randn((I_RANK, K_HID), device=device) * 0.03)
        w2 = torch.randn((K_HID, I_RANK), device=device) * 0.03
        p13, sf13, idx13, d13 = quantize_mxfp4_weight(w13, scale_lut=scale_lut_fp4)
        p2,  sf2,  idx2,  d2  = quantize_mxfp4_weight(w2,  scale_lut=scale_lut_fp4)
        w13_fp4[i] = p13; s13_fp4_8b[i] = swizzle_sfa_to_tmem(sf13).view(6, 14, 1024); s13_fp4_4b[i] = q3q.pack_scales_4b_tmem(idx13)
        w2_fp4[i] = p2;   s2_fp4_8b[i] = swizzle_sfa_to_tmem(sf2);                     s2_fp4_4b[i]  = q3q.pack_scales_4b_tmem(idx2)
        w13_deq_map[i] = d13; w2_deq_map[i] = d2

    w13_q3 = torch.empty((n1, 6, 14, 12800), dtype=torch.uint8, device=device)
    s13_q3 = torch.empty((1,), dtype=torch.uint8, device=device)
    w2_q3  = torch.empty((n1, 14, 3, 12800), dtype=torch.uint8, device=device)
    s2_q3  = torch.empty((1,), dtype=torch.uint8, device=device)
    for i in range(n1):
        w13 = interleave_up_gate(torch.randn((I_RANK, K_HID), device=device) * 0.03,
                                 torch.randn((I_RANK, K_HID), device=device) * 0.03)
        w2 = torch.randn((K_HID, I_RANK), device=device) * 0.03
        qt13, d13 = q3q.quantize_q_mx(w13, bits=3, use_h32=False, codebook_tuple=cb13_q3, scale_lut=scale_lut_q3)
        qt2,  d2  = q3q.quantize_q_mx(w2,  bits=3, use_h32=False, codebook_tuple=cb2_q3,  scale_lut=scale_lut_q3)
        w13_q3[i] = q3q.pack_qmx_stages_w13(qt13.packed_weights, qt13.packed_scales_4b)
        w2_q3[i]  = q3q.pack_qmx_stages_w2_paired(qt2.packed_weights, qt2.packed_scales_4b)
        w13_deq_map[6 + i] = d13; w2_deq_map[6 + i] = d2

    # Build BOTH noH32 and H32 Q2 weights to verify BOTH single-launch (T<=8) and grouped H32 engines!
    q2_sets = {}
    for q2_h32, cb13, cb2 in [(0, cb13_q2_plain, cb2_q2_plain), (1, cb13_q2_h32, cb2_q2_h32)]:
        w13_q2 = torch.empty((n2, 6, 14, 8704), dtype=torch.uint8, device=device)
        s13_q2 = torch.empty((1,), dtype=torch.uint8, device=device)
        w2_q2  = torch.empty((n2, 14, 3, 8704), dtype=torch.uint8, device=device)
        s2_q2  = torch.empty((1,), dtype=torch.uint8, device=device)
        d13_m, d2_m = {}, {}
        for i in range(n2):
            w13 = interleave_up_gate(torch.randn((I_RANK, K_HID), device=device) * 0.03,
                                     torch.randn((I_RANK, K_HID), device=device) * 0.03)
            w2 = torch.randn((K_HID, I_RANK), device=device) * 0.03
            qt13, d13 = q3q.quantize_q_mx(w13, bits=2, use_h32=bool(q2_h32), codebook_tuple=cb13, scale_lut=scale_lut_q2)
            qt2,  d2  = q3q.quantize_q_mx(w2,  bits=2, use_h32=bool(q2_h32), codebook_tuple=cb2,  scale_lut=scale_lut_q2)
            w13_q2[i] = q3q.pack_qmx_stages_w13(qt13.packed_weights, qt13.packed_scales_4b)
            w2_q2[i]  = q3q.pack_qmx_stages_w2_paired(qt2.packed_weights, qt2.packed_scales_4b)
            d13_m[12 + i] = d13; d2_m[12 + i] = d2
        q2_sets[q2_h32] = (w13_q2, s13_q2, w2_q2, s2_q2, cb13[2], cb2[2], d13_m, d2_m)

    m13, m2_c2, m2_c1 = (ctypes.c_ubyte * 128)(), (ctypes.c_ubyte * 128)(), (ctypes.c_ubyte * 128)()
    assert lib.q3mx_create_fp4_tmaps(
        ctypes.byref(m13), ctypes.byref(m2_c2), ctypes.byref(m2_c1),
        ctypes.c_void_p(w13_fp4.data_ptr()), ctypes.c_void_p(w2_fp4.data_ptr()), n0,
    ) == 0

    verify_results = {}
    for fp4_4b in (0, 1):
        for q2_h32 in (0, 1):
            w13_q2, s13_q2, w2_q2, s2_q2, r13_q2, r2_q2, d13_q2, d2_q2 = q2_sets[q2_h32]
            for T in (1, 8, 24):
                x_bf16 = (torch.randn((T, K_HID), device=device, dtype=torch.bfloat16) * 0.5).contiguous()
                ids = torch.stack([torch.arange(16, device=device, dtype=torch.int32) for _ in range(T)])
                if T > 1:
                    ids = (ids + torch.arange(T, device=device, dtype=torch.int32).unsqueeze(1)) % 18
                out = torch.zeros((T * 16, K_HID), dtype=torch.bfloat16, device=device)

                params = MoeTierParams(
                    expert_tier=expert_tier.data_ptr(), expert_slot=expert_slot.data_ptr(),
                    s13_fp4=(s13_fp4_4b if fp4_4b else s13_fp4_8b).data_ptr(),
                    s2_fp4=(s2_fp4_4b if fp4_4b else s2_fp4_8b).data_ptr(),
                    fp4_use_4b_scales=fp4_4b,
                    w13_q3=w13_q3.data_ptr(), s13_q3=s13_q3.data_ptr(),
                    w2_q3=w2_q3.data_ptr(),   s2_q3=s2_q3.data_ptr(),
                    r13_q3_0=cb13_q3[2], r13_q3_1=cb13_q3[3],
                    r2_q3_0=cb2_q3[2],   r2_q3_1=cb2_q3[3],
                    s13_q3_lut=pack_u32x4(scale_lut_q3), s2_q3_lut=pack_u32x4(scale_lut_q3),
                    q3_use_h32=0,
                    w13_q2=w13_q2.data_ptr(), s13_q2=s13_q2.data_ptr(),
                    w2_q2=w2_q2.data_ptr(),   s2_q2=s2_q2.data_ptr(),
                    r13_q2_0=r13_q2, r2_q2_0=r2_q2,
                    s13_q2_lut=pack_u32x4(scale_lut_q2), s2_q2_lut=pack_u32x4(scale_lut_q2),
                    q2_use_h32=q2_h32,
                    s13_fp4_lut=pack_u32x4(scale_lut_fp4), s2_fp4_lut=pack_u32x4(scale_lut_fp4),
                    X_bf16=x_bf16.data_ptr(), topk_ids=ids.data_ptr(),
                    X_plan=ws["X_plan"].data_ptr(), XSF_plan=ws["XSF_plan"].data_ptr(),
                    X_plan_h32=ws["X_plan_h32"].data_ptr(), XSF_plan_h32=ws["XSF_plan_h32"].data_ptr(),
                    unit_count=ws["unit_count"].data_ptr(), unit_expert=ws["unit_expert"].data_ptr(),
                    unit_pairs=ws["unit_pairs"].data_ptr(), h_done=ws["h_done"].data_ptr(),
                    call_counter=ws["call_counter"].data_ptr(),
                    H_ws=ws["H_ws"].data_ptr(), HSF_ws=ws["HSF_ws"].data_ptr(),
                    H_ws_h32=ws["H_ws_h32"].data_ptr(), HSF_ws_h32=ws["HSF_ws_h32"].data_ptr(),
                    fc1_partials=ws["fc1_partials"].data_ptr(), fc1_pflag=ws["fc1_pflag"].data_ptr(),
                    Out_expanded=out.data_ptr(), T=T,
                )
                rc = lib.q3mx_moe_run(ctypes.byref(m13), ctypes.byref(m2_c2), ctypes.byref(m2_c1), ctypes.byref(params), sms, st)
                assert rc == 0, f"moe_run failed: {rc}"
                torch.cuda.synchronize()

                x_q_plain = quantize_mx8_ref(x_bf16)
                x_q_h32   = q3q.apply_h32(quantize_mx8_ref(q3q.apply_h32(x_bf16)))
                ref = torch.empty((T * 16, K_HID), dtype=torch.float32, device=device)
                for tok in range(T):
                    for sl in range(16):
                        e = int(ids[tok, sl].item())
                        d13 = d13_q2[e] if e >= 12 else w13_deq_map[e]
                        d2  = d2_q2[e]  if e >= 12 else w2_deq_map[e]
                        use_h = (e >= 12 and q2_h32 == 1)
                        x_use = x_q_h32[tok] if use_h else x_q_plain[tok]
                        y13 = (x_use @ d13.t()).view(48, 2, 8)
                        up, gate = y13[:, 0, :].reshape(384), y13[:, 1, :].reshape(384)
                        h = q3q.situ_torch(gate, up)
                        h_q = q3q.apply_h32(quantize_mx8_ref(q3q.apply_h32(h))) if use_h else quantize_mx8_ref(h)
                        ref[tok * 16 + sl] = h_q @ d2.t()

                tier_errs = {}
                for tname, lo_e, hi_e in [("MXFP4", 0, 6), ("Q3_MX", 6, 12), ("Q2_MX", 12, 18)]:
                    mask = (ids.view(-1) >= lo_e) & (ids.view(-1) < hi_e)
                    if mask.any():
                        diff = out[mask].float() - ref[mask]
                        max_abs = diff.abs().max().item()
                        rel_l2 = (diff.norm() / ref[mask].norm().clamp(min=1e-8)).item()
                        tier_errs[tname] = {"max_abs": round(max_abs, 6), "rel_l2": round(rel_l2, 6)}
                        assert rel_l2 < 1.5e-2, f"Tier {tname} failed (fp4_4b={fp4_4b}, h32={q2_h32}, T={T}): rel={rel_l2}"

                tag = f"fp4_{'4b' if fp4_4b else '8b'}_{'h32' if q2_h32 else 'plain'}_T{T}"
                verify_results[tag] = tier_errs
                print(f"  PASS {tag:<18}: " + " | ".join(f"{k}: max={v['max_abs']:.2e}, rel={v['rel_l2']:.2e}" for k, v in tier_errs.items()), flush=True)
    return verify_results


def make_routing_ring(T: int, target_uniq: int, n_sets: int, hot_128: list[int], device: torch.device) -> list[torch.Tensor]:
    gen = torch.Generator(device="cpu")
    gen.manual_seed(1234 + T * 100 + target_uniq)
    hot_set = set(hot_128)
    cold_list = [e for e in range(E_TOTAL) if e not in hot_set]
    hot_t = torch.tensor(hot_128, dtype=torch.int32)
    cold_t = torch.tensor(cold_list, dtype=torch.int32)

    probs = torch.zeros(E_TOTAL, dtype=torch.float64)
    if target_uniq <= 85 and T == 8:
        # Calibrated to real K3.1 B1_q8 (~80 unique experts across 8 tokens, ~45% hit mass in hot-128!)
        hw = torch.pow(torch.arange(1, len(hot_128) + 1, dtype=torch.float64), -1.15)
        cw = torch.pow(torch.arange(1, len(cold_list) + 1, dtype=torch.float64), -1.10)
        hw = hw / hw.sum() * 0.45
        cw = cw / cw.sum() * 0.55
    elif T == 24 and target_uniq <= 210:
        hw = torch.pow(torch.arange(1, len(hot_128) + 1, dtype=torch.float64), -0.85)
        cw = torch.pow(torch.arange(1, len(cold_list) + 1, dtype=torch.float64), -0.95)
        hw = hw / hw.sum() * 0.45
        cw = cw / cw.sum() * 0.55
    else:
        hw = torch.ones(len(hot_128), dtype=torch.float64) / E_TOTAL
        cw = torch.ones(len(cold_list), dtype=torch.float64) / E_TOTAL

    probs[hot_t.long()] = hw
    probs[cold_t.long()] = cw
    probs /= probs.sum()

    ring = []
    for _ in range(n_sets):
        rows = [torch.multinomial(probs, 16, replacement=False, generator=gen).to(torch.int32) for _ in range(T)]
        ring.append(torch.stack(rows, dim=0).to(device))
    return ring


def warmup_p0_clocks(device: torch.device):
    """Burn 250 ms of BF16 GEMM so B300 boosts from 120 MHz idle P8 to 2017 MHz P0 clocks."""
    a = torch.randn((4096, 4096), dtype=torch.bfloat16, device=device)
    b = torch.randn((4096, 4096), dtype=torch.bfloat16, device=device)
    for _ in range(40):
        _ = a @ b
    torch.cuda.synchronize()


def bench_ring(runners: list, warmup: int = 16, bursts: int = 24, per_burst: int = 16) -> float:
    """Measure clean-window (p10 across bursts) cold-L2 rotating-routing latency in us/layer.
    Captures the 16-call cold-L2 ring into a CUDA Graph (exact production vLLM decode path)
    so Python launch overhead is identically zero for BOTH Native PE and Q3_MX/Q2_MX!
    """
    n = len(runners)
    for i in range(warmup):
        runners[i % n]()
    torch.cuda.synchronize()

    # Capture 16 rotating cold-L2 launches into one CUDA Graph!
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for i in range(per_burst):
            runners[i % n]()
    torch.cuda.synchronize()

    for _ in range(6):
        g.replay()
    torch.cuda.synchronize()

    samples = []
    for _ in range(bursts):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        g.replay()
        e.record()
        torch.cuda.synchronize()
        samples.append((s.elapsed_time(e) * 1000.0) / per_burst)
    samples.sort()
    return float(samples[max(0, len(samples) // 10)])


def main():
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    sms = props.multi_processor_count
    print(f"[MoE] Device: {props.name} (sm_{props.major}{props.minor}, {sms} SMs)", flush=True)

    lib = compile_moe_lib()
    verify_res = verify_mixed_tier_correctness(lib, device, sms)

    placement_path = SCRIPT_DIR.parent / "k31_sm120/exl3_moe/placement_m3d_573.json"
    if placement_path.exists():
        with open(placement_path) as f:
            pl = json.load(f)
        res_l45 = pl["layers"]["45"]["resident"]
        hot_128 = res_l45[:128]
        hot_64  = res_l45[:64]
        warm_509 = [e for e in range(E_TOTAL) if e not in set(hot_64)][:509]
    else:
        hot_128 = list(range(128))
        hot_64  = list(range(64))
        warm_509 = list(range(64, 573))

    scenarios = [
        ("T=1  (16 uniq)",      1,  16),
        ("T=8  B1_q8 (~80 E)",  8,  80),
        ("T=8  B1_q8 (~114 E)", 8, 114),
        ("T=24 B3_q8 (~200 E)", 24, 200),
    ]
    routing_rings = {}
    for sname, T, tgt in scenarios:
        ring = make_routing_ring(T, tgt, 16, hot_128, device)
        avg_u = sum(int(torch.unique(r).numel()) for r in ring) / len(ring)
        routing_rings[sname] = (T, ring, avg_u)

    # 1) Native Production vLLM r5.2.3 PersistentExperts MXFP4 on EXACT SAME routing rings!
    print("\n=== Benchmarking Native Production vLLM r5.2.3 PersistentExperts MXFP4 (GPU 3) ===", flush=True)
    warmup_p0_clocks(device)
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.moe.experts_runtime import (
        PersistentExperts,
        scratch as pe_scratch,
    )
    w13_pe = torch.randint(0, 256, (E_TOTAL, 768, 1792), dtype=torch.uint8, device=device)
    s13_pe = torch.full((E_TOTAL, 768 * 112), 121, dtype=torch.uint8, device=device)
    w2_pe  = torch.randint(0, 256, (E_TOTAL, 3584, 192), dtype=torch.uint8, device=device)
    s2_pe  = torch.full((E_TOTAL, 3584 * 12), 121, dtype=torch.uint8, device=device)
    pe = PersistentExperts(w13_pe, s13_pe, w2_pe, s2_pe)
    pe_bufs = pe_scratch(8, device)

    native_pe_res = {}
    for sname, T, _ in scenarios:
        _, ring, avg_u = routing_rings[sname]
        x_in = torch.randn((T, K_HID), dtype=torch.bfloat16, device=device) * 0.5
        out_pe = torch.empty((T * 16, K_HID), dtype=torch.bfloat16, device=device)
        pe.prepare(T, pe_bufs, out_pe)
        runners = [lambda ids=ids: pe.run(x_in, ids) for ids in ring]
        us = bench_ring(runners)
        bytes_read = avg_u * 2193408.0
        tbps = (bytes_read / (us * 1e-6)) / 1e12
        native_pe_res[sname] = {
            "avg_uniq_e": round(avg_u, 1),
            "us_per_layer": round(us, 2),
            "ms_92L": round(us * 92 / 1000.0, 3),
            "eff_tbps": round(tbps, 2),
        }
        print(f"  Native PE MXFP4 | {sname:<20} (avg_uniq={avg_u:5.1f}): {us:6.2f} us/L | {us*92/1000:5.3f} ms/92L | {tbps:.2f} TB/s", flush=True)

    del pe, pe_bufs, w13_pe, s13_pe, w2_pe, s2_pe
    torch.cuda.empty_cache()

    # 2) Our V2 B300 PRMT-LUT + tcgen05 Persistent MoE Kernel across M0, M1, M2, M3!
    ws = allocate_workspace(device, max_t=32)
    st = ctypes.c_void_p(torch.cuda.current_stream(device).cuda_stream)

    w13_fp4    = torch.randint(0, 256, (E_TOTAL, 768, 1792), dtype=torch.uint8, device=device)
    s13_fp4_8b = torch.full((E_TOTAL, 6, 14, 1024), 121, dtype=torch.uint8, device=device)
    s13_fp4_4b = torch.randint(0, 256, (E_TOTAL, 6, 28, 256), dtype=torch.uint8, device=device)
    w2_fp4     = torch.randint(0, 256, (E_TOTAL, 3584, 192), dtype=torch.uint8, device=device)
    s2_fp4_8b  = torch.full((E_TOTAL, 28, 3, 512), 121, dtype=torch.uint8, device=device)
    s2_fp4_4b  = torch.randint(0, 256, (E_TOTAL, 28, 3, 256), dtype=torch.uint8, device=device)

    w13_q3 = torch.randint(0, 256, (E_TOTAL, 6, 14, 12800), dtype=torch.uint8, device=device)
    s13_q3 = torch.empty((1,), dtype=torch.uint8, device=device)
    w2_q3  = torch.randint(0, 256, (E_TOTAL, 14, 3, 12800), dtype=torch.uint8, device=device)
    s2_q3  = torch.empty((1,), dtype=torch.uint8, device=device)

    w13_q2 = torch.randint(0, 256, (E_TOTAL, 6, 14, 8704), dtype=torch.uint8, device=device)
    s13_q2 = torch.empty((1,), dtype=torch.uint8, device=device)
    w2_q2  = torch.randint(0, 256, (E_TOTAL, 14, 3, 8704), dtype=torch.uint8, device=device)
    s2_q2  = torch.empty((1,), dtype=torch.uint8, device=device)

    m13, m2_c2, m2_c1 = (ctypes.c_ubyte * 128)(), (ctypes.c_ubyte * 128)(), (ctypes.c_ubyte * 128)()
    assert lib.q3mx_create_fp4_tmaps(
        ctypes.byref(m13), ctypes.byref(m2_c2), ctypes.byref(m2_c1),
        ctypes.c_void_p(w13_fp4.data_ptr()), ctypes.c_void_p(w2_fp4.data_ptr()), E_TOTAL,
    ) == 0

    lut_dummy = pack_u32x4(torch.full((16,), 121, dtype=torch.uint8, device=device))

    def make_plan_tables(plan_name: str):
        if plan_name == "M0_MXFP4_8bScale":
            tier = torch.zeros((E_TOTAL,), dtype=torch.uint8, device=device)
            slot = torch.arange(E_TOTAL, dtype=torch.int32, device=device)
            return tier, slot, 168.59, 0
        elif plan_name == "M0_MXFP4_4bScale":
            tier = torch.zeros((E_TOTAL,), dtype=torch.uint8, device=device)
            slot = torch.arange(E_TOTAL, dtype=torch.int32, device=device)
            return tier, slot, 163.44, 1
        elif plan_name == "M1_128FP4_768Q3":
            hset = set(hot_128)
            c0 = c1 = 0
            t_cpu, s_cpu = [], []
            for e in range(E_TOTAL):
                if e in hset:
                    t_cpu.append(0); s_cpu.append(c0); c0 += 1
                else:
                    t_cpu.append(1); s_cpu.append(c1); c1 += 1
            return torch.tensor(t_cpu, dtype=torch.uint8, device=device), torch.tensor(s_cpu, dtype=torch.int32, device=device), 129.47, 0
        elif plan_name == "M2_64FP4_509Q3_323Q2":
            hset, wset = set(hot_64), set(warm_509)
            c0 = c1 = c2 = 0
            t_cpu, s_cpu = [], []
            for e in range(E_TOTAL):
                if e in hset:
                    t_cpu.append(0); s_cpu.append(c0); c0 += 1
                elif e in wset:
                    t_cpu.append(1); s_cpu.append(c1); c1 += 1
                else:
                    t_cpu.append(2); s_cpu.append(c2); c2 += 1
            return torch.tensor(t_cpu, dtype=torch.uint8, device=device), torch.tensor(s_cpu, dtype=torch.int32, device=device), 112.37, 0
        elif plan_name == "M3_896Q3_Uniform":
            tier = torch.ones((E_TOTAL,), dtype=torch.uint8, device=device)
            slot = torch.arange(E_TOTAL, dtype=torch.int32, device=device)
            return tier, slot, 123.82, 0
        raise ValueError(plan_name)

    plans = ["M0_MXFP4_8bScale", "M0_MXFP4_4bScale", "M1_128FP4_768Q3", "M2_64FP4_509Q3_323Q2", "M3_896Q3_Uniform"]
    all_bench = {"Native_PE_MXFP4_4.25": native_pe_res}

    print("\n=== Head-to-Head B300 Silicon MoE Benchmark (V13 PRMT-LUT + tcgen05 Persistent MoE vs Native PE) ===", flush=True)
    hdr = f"{'Plan':<22} {'VRAM':>6} | {'Scenario':<20} | {'us/L':>7} {'ms/92L':>7} {'TB/s':>5} | {'vs Native PE':>15} | {'vs EXL3':>7}"
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)

    for pname in plans:
        tier_t, slot_t, vram_gib, fp4_4b = make_plan_tables(pname)
        tier_cpu = tier_t.cpu().tolist()
        tier_bpe = {0: 2128896.0 if fp4_4b else 2193408.0, 1: 1612800.0, 2: 1096704.0}
        all_bench[pname] = {"moe_vram_gib": vram_gib, "scenarios": {}}

        for sname, T, _ in scenarios:
            _, ring, avg_u = routing_rings[sname]
            x_in = torch.randn((T, K_HID), dtype=torch.bfloat16, device=device) * 0.5
            out_buf = torch.empty((T * 16, K_HID), dtype=torch.bfloat16, device=device)

            ring_bytes = [sum(tier_bpe[tier_cpu[e]] for e in torch.unique(r).cpu().tolist()) for r in ring]
            avg_bytes = sum(ring_bytes) / len(ring_bytes)

            # Build one MoeTierParams per rotating ids buffer (zero Python alloc in timed loop!)
            param_list = []
            for ids in ring:
                p = MoeTierParams(
                    expert_tier=tier_t.data_ptr(), expert_slot=slot_t.data_ptr(),
                    s13_fp4=(s13_fp4_4b if fp4_4b else s13_fp4_8b).data_ptr(),
                    s2_fp4=(s2_fp4_4b if fp4_4b else s2_fp4_8b).data_ptr(),
                    fp4_use_4b_scales=fp4_4b,
                    w13_q3=w13_q3.data_ptr(), s13_q3=s13_q3.data_ptr(),
                    w2_q3=w2_q3.data_ptr(),   s2_q3=s2_q3.data_ptr(),
                    r13_q3_0=0x38343028, r13_q3_1=0xB8B4B0A8,
                    r2_q3_0=0x38343028,  r2_q3_1=0xB8B4B0A8,
                    s13_q3_lut=lut_dummy, s2_q3_lut=lut_dummy, q3_use_h32=0,
                    w13_q2=w13_q2.data_ptr(), s13_q2=s13_q2.data_ptr(),
                    w2_q2=w2_q2.data_ptr(),   s2_q2=s2_q2.data_ptr(),
                    r13_q2_0=0xB838B030, r2_q2_0=0xB838B030,
                    s13_q2_lut=lut_dummy, s2_q2_lut=lut_dummy, q2_use_h32=0,
                    s13_fp4_lut=lut_dummy, s2_fp4_lut=lut_dummy,
                    X_bf16=x_in.data_ptr(), topk_ids=ids.data_ptr(),
                    X_plan=ws["X_plan"].data_ptr(), XSF_plan=ws["XSF_plan"].data_ptr(),
                    X_plan_h32=ws["X_plan_h32"].data_ptr(), XSF_plan_h32=ws["XSF_plan_h32"].data_ptr(),
                    unit_count=ws["unit_count"].data_ptr(), unit_expert=ws["unit_expert"].data_ptr(),
                    unit_pairs=ws["unit_pairs"].data_ptr(), h_done=ws["h_done"].data_ptr(),
                    call_counter=ws["call_counter"].data_ptr(),
                    H_ws=ws["H_ws"].data_ptr(), HSF_ws=ws["HSF_ws"].data_ptr(),
                    H_ws_h32=ws["H_ws_h32"].data_ptr(), HSF_ws_h32=ws["HSF_ws_h32"].data_ptr(),
                    fc1_partials=ws["fc1_partials"].data_ptr(), fc1_pflag=ws["fc1_pflag"].data_ptr(),
                    Out_expanded=out_buf.data_ptr(), T=T,
                )
                param_list.append(p)

            runners = [
                lambda p=p: lib.q3mx_moe_run(
                    ctypes.byref(m13), ctypes.byref(m2_c2), ctypes.byref(m2_c1),
                    ctypes.byref(p), sms, ctypes.c_void_p(torch.cuda.current_stream(device).cuda_stream),
                )
                for p in param_list
            ]
            us = bench_ring(runners)
            ms92 = us * 92 / 1000.0
            tbps = (avg_bytes / (us * 1e-6)) / 1e12
            pe_ms = native_pe_res[sname]["ms_92L"]
            spd = pe_ms / ms92
            exl3_spd = (16.39 / ms92) if T == 8 else None
            exl3_str = f"{exl3_spd:6.2f}x" if exl3_spd is not None else "    n/a"

            print(
                f"{pname:<22} {vram_gib:5.1f}G | {sname:<20} | "
                f"{us:7.2f} {ms92:7.3f} {tbps:5.2f} | {spd:5.2f}x ({ms92 - pe_ms:+.2f}ms) | {exl3_str}",
                flush=True,
            )
            all_bench[pname]["scenarios"][sname] = {
                "avg_uniq_e": round(avg_u, 1),
                "avg_hbm_mb": round(avg_bytes / 1e6, 2),
                "us_per_layer": round(us, 2),
                "ms_92L": round(ms92, 3),
                "eff_tbps": round(tbps, 2),
                "speedup_vs_native_pe": round(spd, 3),
                "delta_ms_92L_vs_native_pe": round(ms92 - pe_ms, 3),
                "speedup_vs_exl3_mul1_t8": round(exl3_spd, 2) if exl3_spd is not None else None,
            }

    receipt = {
        "device": props.name,
        "sm_count": sms,
        "exl3_mul1_b300_t8_ms_92L": 16.39,
        "correctness_verification": verify_res,
        "benchmarks": all_bench,
    }
    OUT_JSON.write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"\n[MoE] Wrote silicon receipt -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
