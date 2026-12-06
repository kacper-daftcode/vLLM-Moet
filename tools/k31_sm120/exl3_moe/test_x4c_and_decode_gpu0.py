#!/usr/bin/env python3
"""GPU-0 Parity, CUDA-Graph & Timing Verification for Plan M3d EXL3 MoE
(`libk31_exl3_moe_sm120.so` decode + `libk31_exl3_x4c_bridge.so` x4c SASS cubins vs `grouped_mm`)."""
import sys
import torch
import torch.nn.functional as F

sys.path.insert(0, "/opt/vllm-moet/k31/cpu_tier")
from k31_exl3_moe_runtime import K31Exl3MoERuntime, HIDDEN, TOPK

dev = torch.device("cuda:0")
torch.cuda.set_device(dev)
print(
    f"=== Plan M3d GPU-0 Parity & Timing (x4c vs grouped_mm vs decode) on {torch.cuda.get_device_name(dev)} ===",
    flush=True,
)

rt_x4c = K31Exl3MoERuntime("/exl3_moe", prefill_backend="auto")
rt_gmm = K31Exl3MoERuntime("/exl3_moe", prefill_backend="grouped_mm")

# Load real quantized Layer 1 (800 resident: 64@K4 + 736@K3 + 96 cold)
st_x4c = rt_x4c.load_layer(0, 1, rank=0, device=dev)
st_gmm = rt_gmm.load_layer(0, 1, rank=0, device=dev)
w_info = rt_x4c.warmup(dev, max_decode_tokens=8)
rt_gmm.warmup(dev, max_decode_tokens=8)
print(
    f"Loaded L1: k3={st_x4c.counts_by_hk.get(6, 0)}, k4={st_x4c.counts_by_hk.get(8, 0)}, "
    f"cold={len(st_x4c.cold_ids)}, dev_mb={st_x4c.device_bytes/1e6:.1f}, warmup={w_info}",
    flush=True,
)
assert w_info["x4c_ready"], f"x4c not ready: {w_info}"

# Load real Layer 1 test activations [512, 3584] bf16
x_obj = torch.load("/acts/L1.moe_latent_test.pt", map_location="cpu", weights_only=True)
x_real = (x_obj["X"] if isinstance(x_obj, dict) else x_obj).to(dtype=torch.bfloat16, device=dev).contiguous()
print(f"Loaded real L1 test acts: {tuple(x_real.shape)} {x_real.dtype}", flush=True)

k_row = st_x4c.k_row_cpu
k4_ids = [i for i, k in enumerate(k_row) if k == 4]
k3_ids = [i for i, k in enumerate(k_row) if k == 3]
cold_ids = [i for i, k in enumerate(k_row) if k == 0]
print(f"IDs check: k4={len(k4_ids)}, k3={len(k3_ids)}, cold={len(cold_ids)}", flush=True)

g = torch.Generator(device="cpu").manual_seed(20261205)


def make_routing(T, pool_ids):
    pool = torch.tensor(pool_ids, dtype=torch.int32)
    ids = torch.empty((T, TOPK), dtype=torch.int32)
    for t in range(T):
        perm = torch.randperm(len(pool), generator=g)[:TOPK]
        ids[t] = pool[perm]
    w = torch.softmax(torch.randn((T, TOPK), generator=g), dim=-1).to(torch.float32)
    return ids.to(dev), w.to(dev)


def metrics(a, b):
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    diff = (af - bf).abs()
    if af.norm() > 0 and bf.norm() > 0:
        cos = float(F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item())
    else:
        cos = 1.0 if diff.max().item() == 0.0 else 0.0
    rel = float(diff.norm().item() / max(bf.norm().item(), 1e-12))
    return float(diff.max().item()), cos, rel


print("\n--- 1. Decode (k31_exl3_wide_layer_mixed4_c) vs grouped_mm Reference (T=1,4,8) ---", flush=True)
all_ids = k4_ids + k3_ids + cold_ids
for T in (1, 4, 8):
    x = x_real[:T].contiguous()
    mix_pool = k4_ids[:16] + k3_ids[:32] + cold_ids[:8]
    ids, w = make_routing(T, mix_pool)
    out_dec = torch.empty((T, HIDDEN), dtype=torch.bfloat16, device=dev)
    out_ref = torch.empty((T, HIDDEN), dtype=torch.bfloat16, device=dev)
    rt_x4c.decode(0, x, ids, w, out_dec, add_to_out=False)
    rt_gmm._prefill_grouped_mm(st_gmm, x, ids, w, out_ref, add_to_out=False)
    torch.cuda.synchronize(dev)
    mx, cos, rel = metrics(out_dec, out_ref)
    print(
        f"  decode T={T}: max_abs={mx:.5f} cos={cos:.7f} rel_l2={rel:.5f} "
        f"(out_rms={out_ref.float().pow(2).mean().sqrt().item():.4f})",
        flush=True,
    )
    assert cos > 0.999, f"Decode parity fail T={T}: cos={cos}"

# Cold-only zero test for decode
ids_cold, w_cold = make_routing(4, cold_ids)
out_c = torch.full((4, HIDDEN), 123.0, dtype=torch.bfloat16, device=dev)
rt_x4c.decode(0, x_real[:4], ids_cold, w_cold, out_c, add_to_out=False)
torch.cuda.synchronize(dev)
assert float(out_c.abs().max().item()) == 0.0, f"Cold-only decode leak: {out_c.abs().max().item()}"
print("  decode cold-only zero check: PASS (max_abs=0.0)", flush=True)

# CUDA Graph capture & replay on decode T=8
x_cg = x_real[:8].clone()
ids_cg, w_cg = make_routing(8, k4_ids[:16] + k3_ids[:32] + cold_ids[:8])
out_cg = torch.empty((8, HIDDEN), dtype=torch.bfloat16, device=dev)
out_eg = torch.empty((8, HIDDEN), dtype=torch.bfloat16, device=dev)
s = torch.cuda.Stream(device=dev)
with torch.cuda.stream(s):
    rt_x4c.decode(0, x_cg, ids_cg, w_cg, out_eg, add_to_out=False)
s.synchronize()
cg = torch.cuda.CUDAGraph()
with torch.cuda.graph(cg, stream=s):
    rt_x4c.decode(0, x_cg, ids_cg, w_cg, out_cg, add_to_out=False)
x_cg.copy_(x_real[8:16])
out_cg.zero_()
cg.replay()
rt_x4c.decode(0, x_cg, ids_cg, w_cg, out_eg, add_to_out=False)
torch.cuda.synchronize(dev)
bit_diff = int((out_cg.view(torch.uint16) != out_eg.view(torch.uint16)).sum().item())
print(f"  decode CUDA Graph capture/replay T=8: bit_diff={bit_diff}/{out_cg.numel()} (0 = bit-exact)", flush=True)
assert bit_diff == 0, f"Decode CG mismatch: {bit_diff}"

print("\n--- 2. Prefill Parity: x4c SASS cubins vs grouped_mm Fallback ---", flush=True)
for label, pool in [("mixed_K4+K3+cold", all_ids), ("only_K4", k4_ids), ("only_K3", k3_ids), ("only_cold", cold_ids)]:
    T = 64
    x = x_real[:T].contiguous()
    ids, w = make_routing(T, pool)
    for dtype in (torch.bfloat16, torch.float32):
        for add_to_out in (False, True):
            base = (
                torch.randn((T, HIDDEN), dtype=dtype, device=dev) * 0.1
                if add_to_out
                else torch.zeros((T, HIDDEN), dtype=dtype, device=dev)
            )
            o_x4c = base.clone()
            o_gmm = base.clone()
            b1 = rt_x4c.prefill(0, x, ids, w, o_x4c, add_to_out=add_to_out)
            b2 = rt_gmm.prefill(0, x, ids, w, o_gmm, add_to_out=add_to_out)
            torch.cuda.synchronize(dev)
            assert b1 == "x4c" and b2 == "grouped_mm"
            mx, cos, rel = metrics(o_x4c, o_gmm)
            if label == "only_cold":
                assert mx == 0.0, f"Cold leak in {dtype} add={add_to_out}: {mx}"
            else:
                assert cos > 0.999, f"Prefill parity fail {label} {dtype} add={add_to_out}: cos={cos} rel={rel} mx={mx}"
            if dtype == torch.bfloat16 and not add_to_out:
                print(f"  {label:18s} T={T} bf16 add=F: max_abs={mx:.5f} cos={cos:.7f} rel_l2={rel:.5f}", flush=True)
            elif label == "mixed_K4+K3+cold":
                print(
                    f"  {label:18s} T={T} {str(dtype).split('.')[1]:8s} add={str(add_to_out)[0]}: "
                    f"max_abs={mx:.5f} cos={cos:.7f} rel_l2={rel:.5f}",
                    flush=True,
                )

print("\n--- 3. Prefill Scaling Timing (T=64, 512, 2048, 4608, mixed K4+K3+cold, fp32 acc) ---", flush=True)
for T in (64, 512, 2048, 4608):
    reps = (T + x_real.shape[0] - 1) // x_real.shape[0]
    x = x_real.repeat(reps, 1)[:T].contiguous()
    ids, w = make_routing(T, all_ids)
    o_x4c = torch.empty((T, HIDDEN), dtype=torch.float32, device=dev)
    o_gmm = torch.empty((T, HIDDEN), dtype=torch.float32, device=dev)
    rt_x4c.prefill(0, x, ids, w, o_x4c, add_to_out=False)
    rt_gmm.prefill(0, x, ids, w, o_gmm, add_to_out=False)
    torch.cuda.synchronize(dev)
    mx, cos, rel = metrics(o_x4c, o_gmm)
    assert cos > 0.999, f"Scaling parity fail T={T}: cos={cos}"

    def bench(fn, iters=10):
        for _ in range(3):
            fn()
        torch.cuda.synchronize(dev)
        e0 = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        e1 = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        for i in range(iters):
            e0[i].record()
            fn()
            e1[i].record()
        torch.cuda.synchronize(dev)
        ts = sorted(e0[i].elapsed_time(e1[i]) for i in range(iters))
        return ts[len(ts) // 2]

    ms_x4c = bench(lambda: rt_x4c.prefill(0, x, ids, w, o_x4c, add_to_out=False), iters=8 if T >= 2048 else 15)
    ms_gmm = bench(lambda: rt_gmm.prefill(0, x, ids, w, o_gmm, add_to_out=False), iters=8 if T >= 2048 else 15)
    print(
        f"  T={T:4d}: cos={cos:.7f} rel_l2={rel:.5f} | "
        f"x4c={ms_x4c:6.2f} ms vs grouped_mm={ms_gmm:6.2f} ms | speedup={ms_gmm/ms_x4c:.2f}x",
        flush=True,
    )

print("\n=== ALL PLAN M3D GPU-0 DECODE + X4C PREFILL PARITY & TIMING TESTS PASSED ===", flush=True)
