#!/usr/bin/env python3
"""Phase 2 (D1) Silicon Benchmark & Real-Weight Accuracy Audit on NVIDIA B300 (sm_103a).

Evaluates Dense BF16 -> Native B300 tcgen05 MXFP6 (E3M2, 6.25 bpw) & MXFP8 (E4M3, 8.25 bpw)
using hardware TMA (CU_TENSOR_MAP_DATA_TYPE_16U6_ALIGN16B & UINT8) +
tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale on exact Kimi-K3.1-Pro dense shapes:
  - kda_in_proj_qkvgfab: N=6144, K=7168 (TP8)
  - shared_gate_up:      N=1536, K=7168 (TP8)
  - kda_o_proj:          N=7168, K=1536 (TP8)
  - dsa_o_proj:          N=7168, K=6144 (TP8)
at T = 1, 8, 24, 512 (rotating cold-L2 latency in us, effective HBM3e TB/s, numerical
correctness vs FP32 reference, and real-weight SQNR / cosine similarity on
/data/models/Kimi-K3.1-Pro shards 5, 45, 85).
"""
from __future__ import annotations

import ctypes
import json
import math
import subprocess
from pathlib import Path

import torch

SCRIPT_DIR = Path(__file__).resolve().parent
CU_SRC = SCRIPT_DIR / "d1_tcgen05_dense.cu"
BUILD_DIR = Path("/tmp/q3mx-bench")
SO_PATH = BUILD_DIR / "libd1_tcgen05_dense.so"
MODEL_DIR = Path("/data/models/Kimi-K3.1-Pro")
OUT_JSON = SCRIPT_DIR / "bench_d1_dense_b300.json"


def build_e3m2_lut(device: torch.device) -> torch.Tensor:
    lut = []
    for code in range(64):
        s = -1.0 if (code >> 5) & 1 else 1.0
        e = (code >> 2) & 7
        m = code & 3
        if e == 0:
            val = s * (m / 4.0) * (2.0 ** -2)
        else:
            val = s * (1.0 + m / 4.0) * (2.0 ** (e - 3))
        lut.append(val)
    return torch.tensor(lut, dtype=torch.float32, device=device)


def compile_d1_lib() -> ctypes.CDLL:
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    need_build = (not SO_PATH.exists()) or (CU_SRC.stat().st_mtime > SO_PATH.stat().st_mtime)
    if need_build:
        cmd = [
            "nvcc",
            "-gencode", "arch=compute_103a,code=sm_103a",
            "-O3",
            "-std=c++17",
            "--shared",
            "-Xcompiler", "-fPIC",
            str(CU_SRC),
            "-o", str(SO_PATH),
            "-lcuda",
        ]
        print("[D1] Compiling:", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(str(SO_PATH))
    lib.d1_create_tmap.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.d1_create_tmap.restype = ctypes.c_int
    lib.d1_quantize_x.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.d1_quantize_x.restype = ctypes.c_int
    lib.d1_gemm_run.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.d1_gemm_run.restype = ctypes.c_int
    return lib


def swizzle_sfa_to_tmem(sf_u8: torch.Tensor) -> torch.Tensor:
    N, K32 = sf_u8.shape
    assert N % 128 == 0 and K32 % 4 == 0
    t = sf_u8.view(N // 128, 4, 32, K32 // 4, 4)
    return t.permute(0, 3, 2, 1, 4).contiguous().view(N // 128, K32 // 4, 512)


@torch.no_grad()
def quantize_weight_mxfp8(w_bf16: torch.Tensor):
    N, K = w_bf16.shape
    w = w_bf16.float().view(N, K // 32, 32)
    amax = w.abs().amax(dim=-1)
    bits = amax.view(torch.int32)
    e = (bits >> 23) & 0xFF
    mant = bits & 0x7FFFFF
    sf = torch.where(e == 0, torch.zeros_like(e), (e - 8 + (mant > 0x600000).to(torch.int32)).clamp(0, 254))
    sf_u8 = sf.to(torch.uint8)
    scale_f32 = torch.pow(2.0, sf.float() - 127.0)
    inv_scale = torch.where(sf == 0, torch.zeros_like(scale_f32), torch.pow(2.0, 127.0 - sf.float()))
    q_fp8 = (w * inv_scale.unsqueeze(-1)).to(torch.float8_e4m3fn)
    w_deq = (q_fp8.float() * scale_f32.unsqueeze(-1)).view(N, K)
    return q_fp8.view(torch.uint8).view(N, K).contiguous(), sf_u8.contiguous(), w_deq


@torch.no_grad()
def quantize_weight_mxfp6_e3m2(w_bf16: torch.Tensor, e3m2_lut: torch.Tensor):
    N, K = w_bf16.shape
    w = w_bf16.float().view(N, K // 32, 32)
    amax = w.abs().amax(dim=-1).clamp(min=1e-30)
    base_exp = (torch.ceil(torch.log2(amax / 28.0)).to(torch.int32) + 127).clamp(1, 254)
    pos_lut = e3m2_lut[:32]
    mids = 0.5 * (pos_lut[:-1] + pos_lut[1:])

    best_err = torch.full((N, K // 32), float("inf"), device=w.device)
    best_exp = base_exp.clone()
    best_codes = torch.zeros((N, K // 32, 32), dtype=torch.int32, device=w.device)

    sign_bit = (w < 0).to(torch.int32) << 5
    w_abs = w.abs()
    for delta in (-1, 0, 1):
        cand_exp = (base_exp + delta).clamp(1, 254)
        inv_sc = torch.pow(2.0, 127.0 - cand_exp.float()).unsqueeze(-1)
        sc = torch.pow(2.0, cand_exp.float() - 127.0).unsqueeze(-1)
        mag_idx = torch.bucketize(w_abs * inv_sc, mids)
        codes = sign_bit | mag_idx.to(torch.int32)
        recon = e3m2_lut[codes] * sc
        err = (recon - w).pow(2).sum(dim=-1)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_exp = torch.where(better, cand_exp, best_exp)
        best_codes = torch.where(better.unsqueeze(-1), codes, best_codes)

    sf_u8 = best_exp.to(torch.uint8)
    w_deq = (e3m2_lut[best_codes] * torch.pow(2.0, best_exp.float() - 127.0).unsqueeze(-1)).view(N, K)

    c4 = best_codes.view(N, K // 4, 4)
    p24 = c4[..., 0] | (c4[..., 1] << 6) | (c4[..., 2] << 12) | (c4[..., 3] << 18)
    w_packed = torch.stack(
        [
            (p24 & 0xFF).to(torch.uint8),
            ((p24 >> 8) & 0xFF).to(torch.uint8),
            ((p24 >> 16) & 0xFF).to(torch.uint8),
        ],
        dim=-1,
    ).reshape(N, K * 3 // 4).contiguous()
    return w_packed, sf_u8.contiguous(), w_deq


@torch.no_grad()
def quantize_x_mxfp8_ref(x_bf16: torch.Tensor) -> torch.Tensor:
    T, K = x_bf16.shape
    x = x_bf16.float().view(T, K // 32, 32)
    amax = x.abs().amax(dim=-1)
    bits = amax.view(torch.int32)
    e = (bits >> 23) & 0xFF
    mant = bits & 0x7FFFFF
    sf = torch.where(e == 0, torch.zeros_like(e), (e - 8 + (mant > 0x600000).to(torch.int32)).clamp(0, 254))
    inv_sc = torch.where(sf == 0, torch.zeros_like(amax), torch.pow(2.0, 127.0 - sf.float()))
    sc = torch.pow(2.0, sf.float() - 127.0)
    q = (x * inv_sc.unsqueeze(-1)).to(torch.float8_e4m3fn)
    return (q.float() * sc.unsqueeze(-1)).view(T, K)


def sqnr_db(ref: torch.Tensor, approx: torch.Tensor) -> float:
    r = ref.float()
    a = approx.float()
    sig = r.pow(2).sum().item()
    err = (r - a).pow(2).sum().item()
    if err == 0.0:
        return 99.0
    return 10.0 * math.log10(sig / err)


def cosine_sim(ref: torch.Tensor, approx: torch.Tensor) -> float:
    r = ref.float().reshape(-1)
    a = approx.float().reshape(-1)
    return torch.nn.functional.cosine_similarity(r.unsqueeze(0), a.unsqueeze(0)).item()


def bench_rotating_cold_l2(runners: list, warmup: int = 20, iters: int = 120) -> float:
    """Back-to-back GPU-side cold-L2 benchmark cycling through >=320 MB of distinct weight copies!
    Matches vLLM decode.py & CUDA-graph step timing (no host sync bubble between launches,
    100% cold L2 because working set >> 128 MB B300 L2!)."""
    n = len(runners)
    for i in range(warmup):
        runners[i % n]()
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for i in range(iters):
        runners[i % n]()
    end.record()
    torch.cuda.synchronize()
    return (start.elapsed_time(end) * 1000.0) / iters  # us / launch


def load_real_k31_dense_weights(device: torch.device) -> list[dict]:
    from safetensors import safe_open

    samples = []
    for shard_num, layer in [(5, 4), (45, 44), (85, 84)]:
        sf_path = MODEL_DIR / f"model-{shard_num:05d}-of-000096.safetensors"
        with safe_open(str(sf_path), framework="pt", device="cpu") as f:
            keys = set(f.keys())
            pfx = f"language_model.model.layers.{layer}."
            if (pfx + "self_attn.q_proj.weight") in keys:
                parts = [f.get_slice(pfx + f"self_attn.{p}.weight")[:1536, :]
                         for p in ("q_proj", "k_proj", "v_proj", "g_proj")]
                w = torch.cat(parts, dim=0).to(device=device, dtype=torch.bfloat16)
                samples.append({"shard": shard_num, "layer": layer, "name": "kda_in_proj_qkvgfab", "w": w})
            if (pfx + "block_sparse_moe.shared_experts.gate_proj.weight") in keys:
                wg = f.get_slice(pfx + "block_sparse_moe.shared_experts.gate_proj.weight")[:768, :]
                wu = f.get_slice(pfx + "block_sparse_moe.shared_experts.up_proj.weight")[:768, :]
                w = torch.cat([wg, wu], dim=0).to(device=device, dtype=torch.bfloat16)
                samples.append({"shard": shard_num, "layer": layer, "name": "shared_gate_up", "w": w})
            if (pfx + "self_attn.o_proj.weight") in keys:
                w = f.get_slice(pfx + "self_attn.o_proj.weight")[:, :1536].to(device=device, dtype=torch.bfloat16)
                samples.append({"shard": shard_num, "layer": layer, "name": "kda_o_proj", "w": w})
            if (pfx + "block_sparse_moe.shared_experts.down_proj.weight") in keys:
                w = f.get_slice(pfx + "block_sparse_moe.shared_experts.down_proj.weight")[:, :6144].to(
                    device=device, dtype=torch.bfloat16
                )
                samples.append({"shard": shard_num, "layer": layer, "name": "shared_down_6144", "w": w})

    with open(MODEL_DIR / "model.safetensors.index.json") as f:
        wm = json.load(f)["weight_map"]
    k = "language_model.model.layers.8.self_attn.o_proj.weight"
    if k in wm:
        with safe_open(str(MODEL_DIR / wm[k]), framework="pt", device="cpu") as f:
            w = f.get_slice(k)[:, :6144].to(device=device, dtype=torch.bfloat16)
            samples.append({"shard": wm[k], "layer": 8, "name": "dsa_o_proj_6144", "w": w})
    return samples


def main():
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    print(f"[D1] Device: {props.name} (sm_{props.major}{props.minor}, {props.multi_processor_count} SMs)", flush=True)

    lib = compile_d1_lib()
    e3m2_lut = build_e3m2_lut(device)

    has_fi_mxfp8 = False
    try:
        import flashinfer
        has_fi_mxfp8 = hasattr(flashinfer, "mm_mxfp8") and hasattr(flashinfer, "mxfp8_quantize")
    except Exception:
        pass

    shapes = [
        ("kda_in_proj_qkvgfab", 6144, 7168),
        ("shared_gate_up",      1536, 7168),
        ("kda_o_proj",          7168, 1536),
        ("dsa_o_proj",          7168, 6144),
    ]
    T_list = [1, 8, 24, 512]

    results = {
        "device": props.name,
        "sm_count": props.multi_processor_count,
        "compute_capability": f"{props.major}.{props.minor}",
        "benchmarks": [],
        "real_weight_accuracy": [],
    }
    stream_ptr = ctypes.c_void_p(torch.cuda.current_stream(device).cuda_stream)

    print("\n=== D1 Rotating Cold-L2 Silicon Benchmark (>=320 MB working set > 128 MB L2) ===", flush=True)
    header = (
        f"{'Shape':<21} {'T':>3} | {'BF16 us':>8} {'TB/s':>5} | "
        f"{'MXFP8 us':>8} {'TB/s':>5} {'vsBF16':>6} | "
        f"{'MXFP6 us':>8} {'TB/s':>5} {'vsBF16':>6} | {'FI-FP8':>7} | {'FP8 err':>8} {'FP6 err':>8}"
    )
    print(header, flush=True)
    print("-" * len(header), flush=True)

    for shape_name, N, K in shapes:
        torch.manual_seed(123)
        w_bf16_0 = (torch.randn((N, K), device=device, dtype=torch.bfloat16) * 0.02).contiguous()
        w8_0, sf8_0, w8_deq = quantize_weight_mxfp8(w_bf16_0)
        sfa8_0 = swizzle_sfa_to_tmem(sf8_0)
        w6_0, sf6_0, w6_deq = quantize_weight_mxfp6_e3m2(w_bf16_0, e3m2_lut)
        sfa6_0 = swizzle_sfa_to_tmem(sf6_0)

        w_bytes_bf16 = N * K * 2
        w_bytes_fp8 = N * K + (N * K // 32)
        w_bytes_fp6 = (N * K * 3 // 4) + (N * K // 32)

        # Allocate enough distinct weight copies so EACH format exceeds 320 MB (> 2.5x B300 L2!)
        n_bf16 = max(4, (320 * 1024 * 1024 + w_bytes_bf16 - 1) // w_bytes_bf16)
        n_fp8  = max(8, (320 * 1024 * 1024 + w_bytes_fp8  - 1) // w_bytes_fp8)
        n_fp6  = max(10, (320 * 1024 * 1024 + w_bytes_fp6 - 1) // w_bytes_fp6)

        w_bf16_ring = [w_bf16_0] + [w_bf16_0.clone() for _ in range(n_bf16 - 1)]
        w8_ring, sfa8_ring, tmap8_ring = [], [], []
        for c in range(n_fp8):
            wc = w8_0 if c == 0 else w8_0.clone()
            sc = sfa8_0 if c == 0 else sfa8_0.clone()
            tm = (ctypes.c_ubyte * 128)()
            assert lib.d1_create_tmap(ctypes.byref(tm), ctypes.c_void_p(wc.data_ptr()), 0, N, K) == 0
            w8_ring.append(wc); sfa8_ring.append(sc); tmap8_ring.append(tm)

        w6_ring, sfa6_ring, tmap6_ring = [], [], []
        for c in range(n_fp6):
            wc = w6_0 if c == 0 else w6_0.clone()
            sc = sfa6_0 if c == 0 else sfa6_0.clone()
            tm = (ctypes.c_ubyte * 128)()
            assert lib.d1_create_tmap(ctypes.byref(tm), ctypes.c_void_p(wc.data_ptr()), 4, N, K) == 0
            w6_ring.append(wc); sfa6_ring.append(sc); tmap6_ring.append(tm)

        fi_ring = []
        if has_fi_mxfp8:
            try:
                fi_w0, fi_sf0 = flashinfer.mxfp8_quantize(w_bf16_0, is_sf_swizzled_layout=True)
                for c in range(n_fp8):
                    wc = fi_w0 if c == 0 else fi_w0.clone()
                    sc = fi_sf0 if c == 0 else fi_sf0.clone()
                    fi_ring.append((wc.t(), sc))
            except Exception:
                fi_ring = []

        max_sk = 16
        partials = torch.empty((max_sk, 64, N), dtype=torch.float32, device=device)
        done_cnt = torch.zeros(((N // 128) * 16,), dtype=torch.int32, device=device)

        for T in T_list:
            x_bf16 = (torch.randn((T, K), device=device, dtype=torch.bfloat16) * 0.5).contiguous()
            out_bf16 = torch.empty((T, N), device=device, dtype=torch.bfloat16)
            out_fp8 = torch.empty((T, N), device=device, dtype=torch.bfloat16)
            out_fp6 = torch.empty((T, N), device=device, dtype=torch.bfloat16)

            # Candidate (mode, split_k) configs
            if T <= 8:
                cand_modes = [0, 4]  # fused 4-lane vs prepacked
                n_mma = 8
            elif T <= 24:
                cand_modes = [1, 3]  # fused 4-lane vs prepacked
                n_mma = 24
            else:
                cand_modes = [2]     # N_MMA=128 prepacked L2-shared W
                n_mma = 128

            t_tiles = (T + n_mma - 1) // n_mma
            k_stages = K // 256
            x_swiz = torch.empty((t_tiles, k_stages, n_mma * 256), dtype=torch.uint8, device=device)
            sfb_tmem = torch.empty((t_tiles, k_stages, 1024), dtype=torch.uint8, device=device)

            cand_sks = [1] if T > 24 else [
                sk for sk in (1, 2, 3, 4, 6, 7, 8, 12)
                if sk <= k_stages and (N // 128) * sk <= props.multi_processor_count * 2
            ]

            def build_ring_runners(a_fmt, tmaps, sfas, out_buf, mode, sk):
                prepacked = mode in (2, 3, 4)
                runners = []
                for tm, sfa in zip(tmaps, sfas):
                    def _run(tm=tm, sfa=sfa):
                        if prepacked:
                            rc1 = lib.d1_quantize_x(
                                ctypes.c_void_p(x_bf16.data_ptr()),
                                ctypes.c_void_p(x_swiz.data_ptr()),
                                ctypes.c_void_p(sfb_tmem.data_ptr()),
                                n_mma, T, K, stream_ptr,
                            )
                            assert rc1 == 0
                        rc2 = lib.d1_gemm_run(
                            ctypes.byref(tm),
                            ctypes.c_void_p(sfa.data_ptr()),
                            ctypes.c_void_p(x_bf16.data_ptr()),
                            ctypes.c_void_p(x_swiz.data_ptr()),
                            ctypes.c_void_p(sfb_tmem.data_ptr()),
                            ctypes.c_void_p(out_buf.data_ptr()),
                            ctypes.c_void_p(partials.data_ptr()),
                            ctypes.c_void_p(done_cnt.data_ptr()),
                            a_fmt, mode, T, N, K, sk, stream_ptr,
                        )
                        assert rc2 == 0
                    runners.append(_run)
                return runners

            # Reference
            x_ref = quantize_x_mxfp8_ref(x_bf16)
            ref8 = (x_ref @ w8_deq.t()).to(torch.bfloat16)
            ref6 = (x_ref @ w6_deq.t()).to(torch.bfloat16)

            # Tune (mode, sk)
            best8 = (1e9, cand_modes[0], cand_sks[0])
            best6 = (1e9, cand_modes[0], cand_sks[0])
            for m in cand_modes:
                for sk in cand_sks:
                    done_cnt.zero_()
                    r8 = build_ring_runners(0, tmap8_ring, sfa8_ring, out_fp8, m, sk)
                    u8 = bench_rotating_cold_l2(r8, warmup=6, iters=30)
                    if u8 < best8[0]:
                        best8 = (u8, m, sk)
                    done_cnt.zero_()
                    r6 = build_ring_runners(4, tmap6_ring, sfa6_ring, out_fp6, m, sk)
                    u6 = bench_rotating_cold_l2(r6, warmup=6, iters=30)
                    if u6 < best6[0]:
                        best6 = (u6, m, sk)

            _, best_m8, best_sk8 = best8
            _, best_m6, best_sk6 = best6

            # Verify exact numerical correctness on copy 0
            done_cnt.zero_()
            r8_best = build_ring_runners(0, tmap8_ring, sfa8_ring, out_fp8, best_m8, best_sk8)
            r8_best[0]()
            torch.cuda.synchronize()
            rel8 = ((out_fp8.float() - ref8.float()).norm() / ref8.float().norm().clamp(min=1e-8)).item()

            done_cnt.zero_()
            r6_best = build_ring_runners(4, tmap6_ring, sfa6_ring, out_fp6, best_m6, best_sk6)
            r6_best[0]()
            torch.cuda.synchronize()
            rel6 = ((out_fp6.float() - ref6.float()).norm() / ref6.float().norm().clamp(min=1e-8)).item()

            assert rel8 < 5e-3, f"MXFP8 failed {shape_name} T={T}: rel={rel8}"
            assert rel6 < 5e-3, f"MXFP6 failed {shape_name} T={T}: rel={rel6}"

            # Final high-precision rotating cold-L2 timing
            bf16_runners = [lambda w=w: torch.mm(x_bf16, w.t(), out=out_bf16) for w in w_bf16_ring]
            us_bf16 = bench_rotating_cold_l2(bf16_runners, warmup=20, iters=120)
            us_fp8  = bench_rotating_cold_l2(r8_best, warmup=20, iters=120)
            us_fp6  = bench_rotating_cold_l2(r6_best, warmup=20, iters=120)

            us_fi = None
            if fi_ring:
                try:
                    def make_fi(wc, sc):
                        def _r():
                            xq, xsf = flashinfer.mxfp8_quantize(x_bf16, is_sf_swizzled_layout=True)
                            flashinfer.mm_mxfp8(xq, wc, xsf, sc, out=out_fp8)
                        return _r
                    fi_runners = [make_fi(wc, sc) for wc, sc in fi_ring]
                    us_fi = bench_rotating_cold_l2(fi_runners, warmup=10, iters=60)
                except Exception:
                    us_fi = None

            io_bf16 = w_bytes_bf16 + T * K * 2 + T * N * 2
            io_fp8  = w_bytes_fp8  + T * K * 2 + T * N * 2
            io_fp6  = w_bytes_fp6  + T * K * 2 + T * N * 2
            tb_bf16 = (io_bf16 / (us_bf16 * 1e-6)) / 1e12
            tb_fp8  = (io_fp8  / (us_fp8  * 1e-6)) / 1e12
            tb_fp6  = (io_fp6  / (us_fp6  * 1e-6)) / 1e12

            fi_str = f"{us_fi:7.2f}" if us_fi is not None else f"{'n/a':>7}"
            print(
                f"{shape_name:<21} {T:>3} | {us_bf16:8.2f} {tb_bf16:5.2f} | "
                f"{us_fp8:8.2f} {tb_fp8:5.2f} {us_bf16/us_fp8:5.2f}x | "
                f"{us_fp6:8.2f} {tb_fp6:5.2f} {us_bf16/us_fp6:5.2f}x | "
                f"{fi_str} | {rel8:8.2e} {rel6:8.2e}",
                flush=True,
            )

            results["benchmarks"].append({
                "shape": shape_name,
                "N": N,
                "K": K,
                "T": T,
                "bf16_us": round(us_bf16, 3),
                "bf16_tbps": round(tb_bf16, 3),
                "mxfp8_us": round(us_fp8, 3),
                "mxfp8_tbps": round(tb_fp8, 3),
                "mxfp8_speedup_vs_bf16": round(us_bf16 / us_fp8, 3),
                "mxfp8_mode": best_m8,
                "mxfp8_split_k": best_sk8,
                "mxfp8_rel_l2_vs_ref": rel8,
                "mxfp6_us": round(us_fp6, 3),
                "mxfp6_tbps": round(tb_fp6, 3),
                "mxfp6_speedup_vs_bf16": round(us_bf16 / us_fp6, 3),
                "mxfp6_mode": best_m6,
                "mxfp6_split_k": best_sk6,
                "mxfp6_rel_l2_vs_ref": rel6,
                "flashinfer_mxfp8_us": round(us_fi, 3) if us_fi is not None else None,
            })

        # Free rings before next shape
        del w_bf16_ring, w8_ring, sfa8_ring, w6_ring, sfa6_ring, fi_ring
        torch.cuda.empty_cache()

    print("\n=== D1 Real Kimi-K3.1-Pro Weight Accuracy (Shards 5, 45, 85 -> Layers 4, 44, 84) ===", flush=True)
    samples = load_real_k31_dense_weights(device)
    hdr2 = (
        f"{'Layer':>5} {'Projection':<22} {'Shape':<13} | "
        f"{'MXFP8 W-SQNR':>12} {'W-Cos':>8} {'Out-SQNR':>9} | "
        f"{'MXFP6 W-SQNR':>12} {'W-Cos':>8} {'Out-SQNR':>9}"
    )
    print(hdr2, flush=True)
    print("-" * len(hdr2), flush=True)

    for s in samples:
        w = s["w"]
        N, K = w.shape
        torch.manual_seed(7 + s["layer"])
        x = torch.randn((32, K), device=device, dtype=torch.bfloat16)
        y_bf16 = x.float() @ w.float().t()

        _, _, w8_deq = quantize_weight_mxfp8(w)
        _, _, w6_deq = quantize_weight_mxfp6_e3m2(w, e3m2_lut)
        x_q = quantize_x_mxfp8_ref(x)

        y8 = x_q @ w8_deq.t()
        y6 = x_q @ w6_deq.t()

        w8_sqnr, w8_cos, y8_sqnr = sqnr_db(w, w8_deq), cosine_sim(w, w8_deq), sqnr_db(y_bf16, y8)
        w6_sqnr, w6_cos, y6_sqnr = sqnr_db(w, w6_deq), cosine_sim(w, w6_deq), sqnr_db(y_bf16, y6)

        print(
            f"{s['layer']:>5} {s['name']:<22} {f'{N}x{K}':<13} | "
            f"{w8_sqnr:9.2f} dB {w8_cos:8.6f} {y8_sqnr:6.2f} dB | "
            f"{w6_sqnr:9.2f} dB {w6_cos:8.6f} {y6_sqnr:6.2f} dB",
            flush=True,
        )
        results["real_weight_accuracy"].append({
            "shard": s["shard"],
            "layer": s["layer"],
            "name": s["name"],
            "shape": [N, K],
            "mxfp8_w_sqnr_db": round(w8_sqnr, 3),
            "mxfp8_w_cos": round(w8_cos, 6),
            "mxfp8_out_sqnr_db": round(y8_sqnr, 3),
            "mxfp6_w_sqnr_db": round(w6_sqnr, 3),
            "mxfp6_w_cos": round(w6_cos, 6),
            "mxfp6_out_sqnr_db": round(y6_sqnr, 3),
        })

    by_key = {(b["shape"], b["T"]): b for b in results["benchmarks"]}
    # Note: 69 KDA layers (in_proj + o_proj), 24 DSA layers (o_proj + q/kv/g ~1.5x), 92 shared_gate_up + shared_down
    # Compute exact weighted step delta over the 4 benchmarked K3.1 projection families:
    # 69 KDA (in_proj + o_proj) + 24 DSA (o_proj) + 92 shared (gate_up + down~shared_gate_up)
    def step_ms(key: str, T: int) -> float:
        return (
            69 * (by_key[("kda_in_proj_qkvgfab", T)][key] + by_key[("kda_o_proj", T)][key])
            + 24 * by_key[("dsa_o_proj", T)][key]
            + 92 * (by_key[("shared_gate_up", T)][key] + by_key[("kda_o_proj", T)][key])
        ) / 1000.0

    for T in (1, 8, 24):
        b_ms = step_ms("bf16_us", T)
        f8_ms = step_ms("mxfp8_us", T)
        f6_ms = step_ms("mxfp6_us", T)
        results[f"step_projection_t{T}_ms"] = {
            "bf16_ms": round(b_ms, 3),
            "mxfp8_ms": round(f8_ms, 3),
            "mxfp6_ms": round(f6_ms, 3),
            "mxfp8_delta_ms": round(f8_ms - b_ms, 3),
            "mxfp6_delta_ms": round(f6_ms - b_ms, 3),
        }
        print(
            f"[D1] Dense Step Projection (T={T:2d}): BF16={b_ms:.3f} ms | "
            f"MXFP8={f8_ms:.3f} ms ({f8_ms - b_ms:+.3f} ms, {b_ms/f8_ms:.2f}x) | "
            f"MXFP6={f6_ms:.3f} ms ({f6_ms - b_ms:+.3f} ms, {b_ms/f6_ms:.2f}x)",
            flush=True,
        )

    OUT_JSON.write_text(json.dumps(results, indent=2) + "\n")
    print(f"[D1] Wrote receipt -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
