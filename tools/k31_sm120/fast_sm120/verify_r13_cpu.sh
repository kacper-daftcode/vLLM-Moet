#!/usr/bin/env bash
set -euo pipefail

# Unified 100% CPU-only verification suite inside ephemeral vllm-moet-sm120:k31-hybrid-r13
# ZERO CUDA init, ZERO GPU VRAM, NO --gpus, nice -n 19 ionice -c 3.

LOG="${1:-/opt/moet/diagnostics/r13_build/verify_r13_cpu.log}"

nice -n 19 ionice -c 3 docker run --rm --cap-add SYS_NICE \
  -e CUDA_VISIBLE_DEVICES="" \
  --entrypoint "" \
  -v /opt/moet/diagnostics/r12_levers:/opt/moet/diagnostics/r12_levers:ro \
  -v /opt/moet/diagnostics/plan_m3_exl3_moe:/opt/moet/diagnostics/plan_m3_exl3_moe:ro \
  -v /opt/moet/diagnostics/r13_build:/r13_build:ro \
  vllm-moet-sm120:k31-hybrid-r13 bash -e -o pipefail -c '
echo "========================================================================"
echo "  VLLM-MOET K3.1 HYBRID R13 — UNIFIED 100% CPU-ONLY VERIFICATION SUITE"
echo "========================================================================"
python3 -B -c "import torch; assert not torch.cuda.is_available(), \"CUDA must NOT be available!\"; print(f\"[ENV  ] python={__import__(\"sys\").version.split()[0]} torch={torch.__version__} cuda_available={torch.cuda.is_available()}\")"

echo ""
echo "---- [STEP 1] All --check Idempotency & Anchor Gates ----"
python3 -B /opt/vllm-moet/r13_stage/u1/patch_r13_exl3_sass_k6.py --check
python3 -B /opt/vllm-moet/r13_stage/u2/patch_r13_kv_offload_n1_fix.py --check
python3 -B /opt/vllm-moet/r13_stage/u3/patch_vllm_k31_exl3_moe.py \
  --cpu-tier-dir /opt/vllm-moet/k31/cpu_tier \
  --runtime-src-dir /opt/vllm-moet/r13_stage/u3 \
  --exl3-moe-so /opt/vllm-moet/r13_stage/u3/libk31_exl3_moe_sm120.so \
  --check
python3 -B /opt/vllm-moet/r12_stage/l1/patch_r12_tail_and_slope.py --check
python3 -B /opt/vllm-moet/r12_stage/l2/patch_ar_rmsnorm_fusion.py --check

echo ""
echo "---- [STEP 2] cuobjdump STACK:0 LOCAL:0 Audit Across All 5 SM120 .so Libraries ----"
python3 -B - <<'\''PY'\''
import re, subprocess
from pathlib import Path

libs = [
    Path("/opt/vllm-moet/k31_fast_sm120/ext/k31_exl3_linear_sm120/k31_exl3_linear_sm120.so"),
    Path("/opt/vllm-moet/k31_fast_sm120/ext/k31_fast_ops_sm120/k31_fast_ops_sm120.so"),
    Path("/opt/vllm-moet/k31/cpu_tier/libk31_exl3_moe_sm120.so"),
    Path("/opt/vllm-moet/k31/cpu_tier/libk31_exl3_x4c_bridge.so"),
    Path("/usr/local/lib/python3.14/dist-packages/flashinfer_jit_cache/providers/sm120f/jit_cache/pcie_ipc_comm/pcie_ipc_comm.so"),
]
for so in libs:
    assert so.is_file(), f"Missing library: {so}"
    out = subprocess.check_output(["cuobjdump", "--dump-resource-usage", str(so)], text=True)
    cur_fn, n_fn, max_reg, spills = "<unknown>", 0, 0, []
    for ln in out.splitlines():
        s = ln.strip()
        if s.startswith("Function "):
            cur_fn = s
            n_fn += 1
        elif "STACK:" in s and "LOCAL:" in s:
            m_r = re.search(r"REG:(\d+)", s)
            m_st = re.search(r"STACK:(\d+)", s)
            m_lo = re.search(r"LOCAL:(\d+)", s)
            reg = int(m_r.group(1)) if m_r else 0
            st = int(m_st.group(1)) if m_st else 0
            lo = int(m_lo.group(1)) if m_lo else 0
            max_reg = max(max_reg, reg)
            if st > 0 or lo > 0:
                spills.append((cur_fn, st, lo))
    assert n_fn > 0, f"No device kernels found in {so}"
    assert not spills, f"Spills in {so}: {spills}"
    print(f"[PASS ] {so.name:30s}: {n_fn:3d} kernels, max_REG={max_reg:3d}, STACK=0, LOCAL=0 ({so.stat().st_size:,} B)")

# Also check ZERO link-time libcuda.so on driver-API libraries
for so in (libs[0], libs[3]):
    rd = subprocess.check_output(["readelf", "-d", str(so)], text=True)
    bad = [ln for ln in rd.splitlines() if "(NEEDED)" in ln and "libcuda.so" in ln]
    assert not bad, f"Link-time libcuda.so found in {so}: {bad}"
    print(f"[PASS ] {so.name:30s}: 0 link-time libcuda.so dependencies (dlopen only)")
PY

echo ""
echo "---- [STEP 3] EXL3 SASS K=6 CPU Bit-Exact Emulation + E2E Harness (--cpu-verify) ----"
python3 -B /opt/moet/diagnostics/r12_levers/l2_dual_numa_and_gpu_fusions/bench_exl3_sass_k6_gpu.py --cpu-verify
python3 -B /r13_build/test_exl3_sass_k6_e2e_gpu.py --cpu-verify
python3 -B -c "import py_compile; py_compile.compile(\"/r13_build/test_exl3_sass_k6_e2e_gpu.py\", cfile=\"/tmp/test_exl3_sass_k6_e2e_gpu.pyc\", doraise=True)"
echo "[PASS ] py_compile test_exl3_sass_k6_e2e_gpu.py"

echo ""
echo "---- [STEP 4] K31CompactTieringSpec v2 Original (7/7) + R13 NUMA-1 Pre-Pin Fix (8/8) ----"
python3 -B /opt/moet/diagnostics/r12_levers/l2_dual_numa_and_gpu_fusions/test_kv_offload_v2_cpu.py
python3 -B /r13_build/test_kv_offload_v2_r13_cpu.py

echo ""
echo "---- [STEP 5] Plan M3 EXL3 MoE Runtime CPU Verification (Tests 1-4 + R13 Bundled Opt-In Check) ----"
python3 -B - <<'\''PY'\''
import os, subprocess, sys, tempfile
from pathlib import Path

sys.path.insert(0, "/opt/moet/diagnostics/r12_levers/l3_plan_m3_pipeline")
import test_plan_m3_runtime_cpu as m3t

# Run Tests 1..4 of test_plan_m3_runtime_cpu.py verbatim!
m3t.test_1_cubin_verification()
m3t.test_2_shared_libraries_abi()
m3t.test_3_binary_format_and_loader()
m3t.test_4_mock_decode_and_prefill_routing_parity()

# Test 5 (R13 installed /opt/vllm-moet/k31/cpu_tier): verify self-contained bundled assets + 100% opt-in inertness + opt-in active!
print("\n[TEST 5-R13] Self-contained bundled /opt/vllm-moet/k31/cpu_tier assets + opt-in inert/active verification", flush=True)
ct_dir = Path("/opt/vllm-moet/k31/cpu_tier")
for rel in (
    "vllm_moet_k31_cpu_tier.py",
    "k31_exl3_moe_runtime.py",
    "libk31_exl3_moe_sm120.so",
    "libk31_exl3_x4c_bridge.so",
    "cubins/manifest.json",
    "cubins/SHA256SUMS",
    "cubins/uk3_m16x4c_k3584_n384.cubin",
    "cubins/uk4_m16x4c_k3584_n384.cubin",
    "cubins/dk3_m16x4c_k384_n3584.cubin",
    "cubins/dk4_m16x4c_k384_n3584.cubin",
):
    assert (ct_dir / rel).is_file(), f"Missing bundled asset in r13: {ct_dir / rel}"

# Verify bundled k31_exl3_moe_runtime resolves cubins & both .so strictly from /opt/vllm-moet/k31/cpu_tier!
sys.path.insert(0, str(ct_dir))
import importlib
if "k31_exl3_moe_runtime" in sys.modules:
    del sys.modules["k31_exl3_moe_runtime"]
import k31_exl3_moe_runtime as rt_r13
assert Path(rt_r13.__file__).resolve() == (ct_dir / "k31_exl3_moe_runtime.py").resolve()
v_res = rt_r13.verify_x4c_cubins()
assert len(v_res["cubins"]) == 4
lib_moe = rt_r13.load_exl3_moe_lib()
lib_x4c = rt_r13.load_x4c_bridge_lib()
assert hasattr(lib_moe, "k31_exl3_wide_layer_mixed4_c") and hasattr(lib_x4c, "k31_x4c_layer_mixed_k3k4_c")
print("  [PASS] Self-contained /opt/vllm-moet/k31/cpu_tier loads 4 cubins + both .so with zero host mounts", flush=True)

# 5a: Default VLLM_MOET_K31_EXL3_MOE_DIR="" -> 100% inert stock MXFP4!
env_off = dict(os.environ)
env_off["CUDA_VISIBLE_DEVICES"] = ""
env_off.pop("VLLM_MOET_K31_EXL3_MOE_DIR", None)
env_off["VLLM_MOET_K31_CPU_TIER"] = "1"
code_off = (
    "import sys; sys.path.insert(0, \"/opt/vllm-moet/k31/cpu_tier\"); "
    "import vllm_moet_k31_cpu_tier as ct; "
    "assert ct.EXL3_MOE_DIR == \"\" and ct.EXL3_MOE_ENABLED is False; "
    "assert \"k31_exl3_moe_runtime\" not in sys.modules; "
    "print(\"R13_OPTIN_INERT_OK\")"
)
p_off = subprocess.run([sys.executable, "-B", "-c", code_off], env=env_off, capture_output=True, text=True, check=False)
assert p_off.returncode == 0 and "R13_OPTIN_INERT_OK" in p_off.stdout, f"Inert test failed:\n{p_off.stdout}\n{p_off.stderr}"
print("  [PASS] Default VLLM_MOET_K31_EXL3_MOE_DIR=\"\": EXL3_MOE_ENABLED=False, runtime NOT imported (100% inert!)", flush=True)

# 5b: Opt-in active when VLLM_MOET_K31_EXL3_MOE_DIR is set
with tempfile.TemporaryDirectory() as td:
    pack_dir = Path(td) / "pack_m3d"
    _, _, sel_res, _ = m3t._write_synthetic_plan_layer(
        pack_dir, "m3d_573", m3t.QUANT_DIR / "placement_m3d_573.json", layer=1, rank=0
    )
    env_on = dict(os.environ)
    env_on["CUDA_VISIBLE_DEVICES"] = ""
    env_on["VLLM_MOET_K31_CPU_TIER"] = "1"
    env_on["VLLM_MOET_K31_CPU_TIER_SPARE"] = "8"
    env_on["VLLM_MOET_K31_CPU_TIER_MAX_PROMOTIONS"] = "4"
    env_on["VLLM_MOET_K31_EXL3_MOE_DIR"] = str(pack_dir)
    code_on = (
        "import sys, types; sys.path.insert(0, \"/opt/vllm-moet/k31/cpu_tier\"); "
        "import vllm_moet_k31_cpu_tier as ct; "
        "assert ct.EXL3_MOE_ENABLED is True; "
        f"want = {sel_res!r}; "
        "assert ct._residents_of(1, 896) == want; "
        "layer = types.SimpleNamespace(layer_name=\"model.layers.1.mlp.experts\"); "
        "assert ct.on_create_weights(layer, 896, 3584, 384) == 1; "
        "assert ct.S.layers[0].R == len(want); "
        "print(\"R13_OPTIN_ACTIVE_OK\")"
    )
    p_on = subprocess.run([sys.executable, "-B", "-c", code_on], env=env_on, capture_output=True, text=True, check=False)
    assert p_on.returncode == 0 and "R13_OPTIN_ACTIVE_OK" in p_on.stdout, f"Active test failed:\n{p_on.stdout}\n{p_on.stderr}"
    print(f"  [PASS] Opt-in active (m3d_573): _residents_of(L1) matched {len(sel_res)} IDs, 1-row MXFP4 placeholder, spare=0", flush=True)
print("=== ALL PLAN M3 R13 CPU VERIFICATION TESTS PASSED ===", flush=True)
PY

echo ""
echo "========================================================================"
echo "  ALL R13 CPU-ONLY VERIFICATION GATES PASSED (ZERO GPU VRAM TOUCHED)"
echo "========================================================================"
' 2>&1 | tee "$LOG"
