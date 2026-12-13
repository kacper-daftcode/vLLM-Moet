#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Idempotent, `--check`-Verified SM103a (NVIDIA B300) Patcher Installing:
  - 6-bpw (4/5/6-bpw) EXL3 Dense Linear Runtime (`k31_exl3_linear_sm103.{cu,py}` + 8 SM103a K=6 SASS cubins)
  - 100% GPU-Resident EXL3 MoE Runtime (`k31_exl3_moe_sm103.cu`, `k31_exl3_x4c_bridge_sm103.cu`,
    `k31_exl3_moe_runtime_sm103.py` + 4 SM103a x4c SASS cubins)
into `vllm-moet-b300:k31-266e88c0-r5.2.3` (Python 3.12).

100% Opt-In & Backward-Compatible Contract:
  - Gated by `VLLM_MOET_K31_EXL3=1` (dense) and `VLLM_MOET_K31_EXL3_MOE_DIR=<dir>` (MoE).
  - When both are unset / 0: 100% untouched stock B300 BF16 + MXFP4 serving!
  - Preserves B300 NVSwitch FlashInfer `mnnvl` AllReduce, native DCP8, RecoverSSM,
    FULL CUDA Graphs, and `VLLM_MOET_DRAFT_GQA_SPECIALIZED=1` (Inferact/Kimi-K3.1-Pro-DSpark GQA SW2048).
  - ZERO CPU hybrid offload, ZERO EWMA, ZERO DECODE_PCIE_SPLIT, ZERO PCIe Hypercube!

Usage:
  CUDA_VISIBLE_DEVICES="" python3 -B patch_vllm_k31_exl3_sm103.py --max-jobs 8
  CUDA_VISIBLE_DEVICES="" python3 -B patch_vllm_k31_exl3_sm103.py --check
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import os
import py_compile
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MARKER = "[vllm-moet] k31 exl3 sm103"
DEFAULT_INSTALL_DIR = Path("/opt/vllm-moet/k31_exl3_sm103")


def _apply_edits(path: Path, edits: list[tuple[str, str, str]], check: bool) -> bool:
    if not path.is_file():
        raise FileNotFoundError(f"Missing target file: {path}")
    src = path.read_text(encoding="utf-8")
    cur = src
    changed = False
    for desc, old, new in edits:
        if new in cur:
            continue
        if old not in cur:
            raise RuntimeError(f"Anchor mismatch in {path} for '{desc}': expected snippet not found.")
        cnt = cur.count(old)
        if cnt != 1:
            raise RuntimeError(f"Anchor ambiguity in {path} for '{desc}': matched {cnt} times (expected 1).")
        cur = cur.replace(old, new, 1)
        changed = True
    if changed and not check:
        compile(cur, str(path), "exec")
        path.write_text(cur, encoding="utf-8")
    tag = "OK-PATCHED" if not changed else ("WOULD-PATCH" if check else "PATCHED")
    print(f"[{tag:11s}] {path}", flush=True)
    return changed


def audit_cuobjdump(
    so_path: Path,
    per_kernel_reg_limits: dict[str, int] | None = None,
    required_substrings: tuple[str, ...] = (),
) -> int:
    if not so_path.is_file():
        raise FileNotFoundError(f"Missing compiled library: {so_path}")
    out = subprocess.check_output(["cuobjdump", "--dump-resource-usage", str(so_path)], text=True)
    cur = "<unknown>"
    kernels: dict[str, tuple[int, int, int, int]] = {}
    spills = []
    reg_bad = []
    for ln in out.splitlines():
        s = ln.strip()
        if s.startswith("Function "):
            cur = s[len("Function "):].rstrip(":")
        elif "STACK:" in s and "LOCAL:" in s:
            r = int(re.search(r"REG:(\d+)", s).group(1))
            st = int(re.search(r"STACK:(\d+)", s).group(1))
            lo = int(re.search(r"LOCAL:(\d+)", s).group(1))
            m_sh = re.search(r"SHARED:(\d+)", s)
            sh = int(m_sh.group(1)) if m_sh else 0
            kernels[cur] = (r, st, lo, sh)
            if st > 0 or lo > 0:
                spills.append((cur, r, st, lo))
            if per_kernel_reg_limits:
                for sub, lim in per_kernel_reg_limits.items():
                    if sub in cur and r > lim:
                        reg_bad.append((cur, r, lim))
    if not kernels:
        raise RuntimeError(f"No device kernels in {so_path}")
    if spills:
        raise RuntimeError(f"Register spills in {so_path}: {spills}")
    if reg_bad:
        raise RuntimeError(f"Register budget exceeded in {so_path}: {reg_bad}")
    for sub in required_substrings:
        if not any(sub in k for k in kernels):
            raise RuntimeError(f"Missing kernel matching {sub!r} in {so_path}")
    max_reg = max(v[0] for v in kernels.values())
    print(f"[ok   ] cuobjdump {so_path.name}: {len(kernels)} kernels (max_REG={max_reg}, STACK=0, LOCAL=0)", flush=True)
    return len(kernels)


def verify_no_libcuda_link(so_path: Path) -> None:
    out = subprocess.check_output(["readelf", "-d", str(so_path)], text=True)
    bad = [ln for ln in out.splitlines() if "(NEEDED)" in ln and "libcuda.so" in ln]
    if bad:
        raise RuntimeError(f"Unexpected link-time libcuda.so in {so_path}: {bad}")
    print(f"[ok   ] readelf -d verified 0 link-time libcuda.so in {so_path.name}", flush=True)


def verify_cubin_dir(cdir: Path, expected_count: int) -> None:
    sums_p = cdir / "SHA256SUMS"
    if not sums_p.is_file():
        raise FileNotFoundError(f"Missing SHA256SUMS in {cdir}")
    cnt = 0
    for ln in sums_p.read_text(encoding="utf-8").splitlines():
        st = ln.strip()
        if not st:
            continue
        exp_h, fname = st.split(None, 1)
        fp = cdir / fname.strip()
        if not fp.is_file():
            raise FileNotFoundError(f"Missing cubin {fp}")
        got_h = hashlib.sha256(fp.read_bytes()).hexdigest().lower()
        if got_h != exp_h.strip().lower():
            raise ValueError(f"SHA256 mismatch for {fp}: {got_h} != {exp_h}")
        hdr = subprocess.check_output(["readelf", "-h", str(fp)], text=True)
        if "0x6006702" not in hdr:
            raise ValueError(f"Cubin {fp} is not sm_103a (missing ELF Flags 0x6006702)")
        cnt += 1
    if cnt != expected_count:
        raise ValueError(f"Expected {expected_count} sm_103a cubins in {cdir}, got {cnt}")
    print(f"[ok   ] verified {cnt} sm_103a cubins (SHA256 + ELF 0x6006702) in {cdir}", flush=True)


def install_sources_and_cubins(src_dir: Path, dst_dir: Path, site: Path, check: bool) -> bool:
    changed = False
    files = (
        "k31_exl3_linear_sm103.cu",
        "k31_exl3_linear_sm103.py",
        "k31_exl3_moe_sm103.cu",
        "k31_exl3_x4c_bridge_sm103.cu",
        "k31_exl3_moe_runtime_sm103.py",
    )
    for fn in files:
        sp = src_dir / fn
        dp = dst_dir / fn
        if not sp.is_file():
            raise FileNotFoundError(f"Missing source: {sp}")
        same = dp.is_file() and dp.read_bytes() == sp.read_bytes()
        if not same:
            changed = True
            if not check:
                dst_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(sp, dp)

    for csub, exp_n in (("cubins_k31_exl3_k6_sm103", 8), ("cubins_x4c_sm103", 4)):
        sc = src_dir / csub
        dc = dst_dir / csub
        verify_cubin_dir(sc, exp_n)
        for fp in sorted(sc.iterdir()):
            if not fp.is_file():
                continue
            dp = dc / fp.name
            same = dp.is_file() and dp.read_bytes() == fp.read_bytes()
            if not same:
                changed = True
                if not check:
                    dc.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(fp, dp)
        if not check or not changed:
            verify_cubin_dir(dc, exp_n)

    pth = site / "vllm_moet_k31_exl3_sm103.pth"
    pth_want = str(dst_dir) + "\n"
    if not (pth.is_file() and pth.read_text(encoding="utf-8") == pth_want):
        changed = True
        if not check:
            pth.write_text(pth_want, encoding="utf-8")
    tag = "OK-SYNCED" if not changed else ("WOULD-SYNC" if check else "SYNCED")
    print(f"[{tag:11s}] {dst_dir} (pth: {pth})", flush=True)
    return changed


def build_sm103a_extensions(install_dir: Path, max_jobs: int) -> None:
    # 1. libk31_exl3_moe_sm103.so (pure CUDA runtime C ABI, sm_103a, FUSED_UP_ACT=1)
    moe_src = install_dir / "k31_exl3_moe_sm103.cu"
    moe_so = install_dir / "libk31_exl3_moe_sm103.so"
    print(f"[build] compiling {moe_so.name} (sm_103a, K31_EXL3_ENABLE_FUSED_UP_ACT=1)...", flush=True)
    subprocess.run(
        [
            "nvcc", "-O3", "-arch=sm_103a", "-DK31_EXL3_ENABLE_FUSED_UP_ACT=1",
            "--shared", "-Xcompiler", "-fPIC", "-std=c++17",
            str(moe_src), "-o", str(moe_so),
        ],
        check=True,
    )
    audit_cuobjdump(
        moe_so,
        per_kernel_reg_limits={
            "k31_exl3_moe_up_k3k4_kernel": 64,
            "k31_exl3_moe_down_k3k4_kernel": 64,
            "k31_exl3_moe_up_act_k3k4_kernel": 64,
        },
        required_substrings=(
            "k31_wide_build_and_stage_in_k3k4_kernel",
            "k31_exl3_moe_up_act_k3k4_kernel",
            "k31_exl3_moe_down_k3k4_kernel",
        ),
    )
    lib_m = ctypes.CDLL(str(moe_so))
    lib_m.k31_exl3_fused_up_act_supported_c.restype = ctypes.c_int
    assert lib_m.k31_exl3_fused_up_act_supported_c() == 1

    # 2. libk31_exl3_x4c_bridge_sm103.so (pure CUDA runtime + dynamic dlopen("libcuda.so.1"), sm_103a)
    x4c_src = install_dir / "k31_exl3_x4c_bridge_sm103.cu"
    x4c_so = install_dir / "libk31_exl3_x4c_bridge_sm103.so"
    print(f"[build] compiling {x4c_so.name} (sm_103a)...", flush=True)
    subprocess.run(
        [
            "nvcc", "-O3", "-arch=sm_103a", "--shared", "-Xcompiler", "-fPIC", "-std=c++17",
            str(x4c_src), "-o", str(x4c_so),
        ],
        check=True,
    )
    audit_cuobjdump(x4c_so, required_substrings=("k31_x4c_stage_in_bf16_cs_kernel", "k31_x4c_out_det_gather_kernel"))
    verify_no_libcuda_link(x4c_so)

    # 3. k31_exl3_linear_sm103.so (PyTorch extension, sm_103a, CPU-only build)
    lin_src = install_dir / "k31_exl3_linear_sm103.cu"
    lin_dir = install_dir / "ext" / "k31_exl3_linear_sm103"
    lin_dir.mkdir(parents=True, exist_ok=True)
    for old_so in lin_dir.glob("k31_exl3_linear_sm103*.so"):
        old_so.unlink()
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["TORCH_CUDA_ARCH_LIST"] = "10.3a"
    env["MAX_JOBS"] = str(max(1, int(max_jobs)))
    code = (
        "from torch.utils.cpp_extension import load\n"
        f"m = load(name='k31_exl3_linear_sm103', sources=[{str(lin_src)!r}], "
        "extra_cuda_cflags=['-O3', '-std=c++20'], extra_cflags=['-O3', '-std=c++20'], "
        f"build_directory={str(lin_dir)!r}, verbose=False)\n"
        "for s in ('exl3_gemv_sm103', 'exl3_gemv_k6_fused1_dual_sm103', 'exl3_prefill_sm103', "
        "'exl3_sass_k6_warmup', 'pick_k_splits_fused1_host', 'exl3_k6_3word_decode_host_ref'):\n"
        "    assert hasattr(m, s), f'Missing symbol {s}'\n"
        "print('BUILT_EXL3_LINEAR_SM103_OK')\n"
    )
    print(f"[build] compiling k31_exl3_linear_sm103.so (sm_103a, CPU-only, MAX_JOBS={max_jobs})...", flush=True)
    subprocess.run([sys.executable, "-B", "-c", code], env=env, check=True)
    lin_so = lin_dir / "k31_exl3_linear_sm103.so"
    audit_cuobjdump(
        lin_so,
        per_kernel_reg_limits={"k_exl3_gemv_k6_fused1": 64, "k_exl3_gemvILi6": 64},
        required_substrings=("k_exl3_gemv_k6_fused1", "k_exl3_gemv_k6_fused1_dual"),
    )
    verify_no_libcuda_link(lin_so)


# =============================================================================
# vLLM B300 Edits (all 100% opt-in, idempotent, zero impact when EXL3 off!)
# =============================================================================
IMPORT_LINEAR = (
    f"# {MARKER}\n"
    "try:\n"
    "    import k31_exl3_linear_sm103 as _k31_exl3\n"
    "except ImportError:\n"
    "    _k31_exl3 = None\n"
)

IMPORT_MOE = (
    f"# {MARKER}\n"
    "try:\n"
    "    import k31_exl3_moe_runtime_sm103 as _k31_exl3_moe\n"
    "except ImportError:\n"
    "    _k31_exl3_moe = None\n"
)


def edits_linear_py() -> list[tuple[str, str, str]]:
    return [
        (
            "import optional k31_exl3_linear_sm103",
            "import vllm.envs as envs\n",
            "import vllm.envs as envs\n" + IMPORT_LINEAR,
        ),
        (
            "zero-alloc create_weights hook in UnquantizedLinearMethod",
            '        weight_loader = extra_weight_attrs.pop("weight_loader")\n'
            "        weight = ModelWeightParameter(\n"
            "            data=torch.empty(\n"
            "                sum(output_partition_sizes),\n"
            "                input_size_per_partition,\n"
            "                dtype=params_dtype,\n"
            "            ),\n",
            f"        # {MARKER}: zero-alloc EXL3 dense weights (skip allocating replaced BF16 on GPU)\n"
            "        if _k31_exl3 is not None and _k31_exl3.try_create_exl3_weights(\n"
            "            layer, input_size_per_partition, output_partition_sizes, params_dtype, extra_weight_attrs\n"
            "        ):\n"
            "            return\n"
            '        weight_loader = extra_weight_attrs.pop("weight_loader")\n'
            "        weight = ModelWeightParameter(\n"
            "            data=torch.empty(\n"
            "                sum(output_partition_sizes),\n"
            "                input_size_per_partition,\n"
            "                dtype=params_dtype,\n"
            "            ),\n",
        ),
        (
            "guard UnquantizedLinearMethod.process_weights_after_loading for _exl3",
            "    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:\n"
            "        if current_platform.is_cpu():\n",
            "    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:\n"
            f"        # {MARKER}\n"
            "        if hasattr(layer, '_exl3') or hasattr(layer, '_exl3_pending'):\n"
            "            return\n"
            "        if current_platform.is_cpu():\n",
        ),
        (
            "dispatch _exl3 in UnquantizedLinearMethod.apply",
            "        if envs.VLLM_BATCH_INVARIANT and (\n"
            "            current_platform.is_cuda_alike() or current_platform.is_xpu()\n"
            "        ):\n"
            "            return linear_batch_invariant(x, layer.weight, bias)\n"
            "        return self._gemm_impl(layer, x, layer.weight, bias)\n",
            f"        # {MARKER}\n"
            "        if _k31_exl3 is not None and hasattr(layer, '_exl3'):\n"
            "            return _k31_exl3.exl3_apply_layer(layer, x, bias)\n"
            "        if envs.VLLM_BATCH_INVARIANT and (\n"
            "            current_platform.is_cuda_alike() or current_platform.is_xpu()\n"
            "        ):\n"
            "            return linear_batch_invariant(x, layer.weight, bias)\n"
            "        return self._gemm_impl(layer, x, layer.weight, bias)\n",
        ),
    ]


def edits_model_loader_utils_py() -> list[tuple[str, str, str]]:
    return [
        (
            "import optional k31_exl3_linear_sm103 in model_loader/utils.py",
            "import torch\n",
            "import torch\n" + IMPORT_LINEAR,
        ),
        (
            "install EXL3 dense weights before model.process_weights_after_loading()",
            "    # Model-level post-load hook, after the per-layer quant finalize.\n"
            '    if hasattr(model, "process_weights_after_loading"):\n'
            "        model.process_weights_after_loading()\n",
            f"    # {MARKER}: contiguously load EXL3 dense weights onto B300 HBM3e before pack_projections\n"
            "    if _k31_exl3 is not None and _k31_exl3.is_exl3_enabled() and target_device.type == 'cuda':\n"
            "        from vllm.distributed import get_tensor_model_parallel_rank\n"
            "        _k31_exl3.install_exl3_weights(model, int(get_tensor_model_parallel_rank()), target_device, label=type(model).__name__)\n"
            "    # Model-level post-load hook, after the per-layer quant finalize.\n"
            '    if hasattr(model, "process_weights_after_loading"):\n'
            "        model.process_weights_after_loading()\n",
        ),
    ]


def edits_low_latency_gemm_py() -> list[tuple[str, str, str]]:
    return [
        (
            "skip _exl3/_exl3_pending modules in enable_kimi_k3_low_latency_gemm",
            "        if not (is_linear or is_head):\n"
            "            continue\n"
            '        weight = getattr(child, "weight", None)\n',
            "        if not (is_linear or is_head):\n"
            "            continue\n"
            f"        # {MARKER}: never wrap EXL3 linears in BF16 low-latency GEMM plans\n"
            "        if hasattr(child, '_exl3') or hasattr(child, '_exl3_pending'):\n"
            "            continue\n"
            '        weight = getattr(child, "weight", None)\n',
        ),
    ]


def edits_kda_py() -> list[tuple[str, str, str]]:
    return [
        (
            "guard run_kda_projection_overlap against _exl3",
            "            and projection_aux_stream is not None\n"
            "            and torch.cuda.is_current_stream_capturing()\n"
            "        ):\n"
            "            from vllm.models.kimi_k3.nvidia.low_latency_gemm import (\n",
            "            and projection_aux_stream is not None\n"
            f"            # {MARKER}\n"
            "            and not hasattr(self.in_proj_qkvgfab, '_exl3')\n"
            "            and torch.cuda.is_current_stream_capturing()\n"
            "        ):\n"
            "            from vllm.models.kimi_k3.nvidia.low_latency_gemm import (\n",
        ),
        (
            "guard KDA gemm_rs_ar against _exl3 o_proj",
            "        if self.gemm_rs_ar is not None and self.gemm_rs_ar.should_run(core_attn_out):\n"
            "            return self.gemm_rs_ar.apply(core_attn_out, self.o_proj)\n",
            f"        # {MARKER}\n"
            "        if (\n"
            "            self.gemm_rs_ar is not None\n"
            "            and not hasattr(self.o_proj, '_exl3')\n"
            "            and self.gemm_rs_ar.should_run(core_attn_out)\n"
            "        ):\n"
            "            return self.gemm_rs_ar.apply(core_attn_out, self.o_proj)\n",
        ),
    ]


def edits_dsa_py() -> list[tuple[str, str, str]]:
    return [
        (
            "accept precomp_index_q in KimiK3DSAIndexer.forward (Group B dual launch)",
            "    def forward(\n"
            "        self,\n"
            "        hidden_states: torch.Tensor,\n"
            "        index_q_input: torch.Tensor | None,\n"
            "        positions: torch.Tensor | None = None,\n"
            "        rotary_emb: nn.Module | None = None,\n"
            "    ) -> torch.Tensor:\n"
            "        if index_q_input is None:\n"
            "            # q_lora_rank is None: MultiHeadLatentAttention.forward_native\n"
            "            # passes q_c=None, so the indexer query reads hidden_states.\n"
            "            index_q_input = hidden_states\n"
            "        # A ShardQ step scores this rank's rows only: project and quantize the\n"
            "        # query of just those (the op detects the compact query).\n"
            "        rows = self._shardq_indexer_rows() if self.use_fused_k_insert else None\n"
            "        if rows is not None:\n"
            "            index_q_input = index_q_input[rows]\n"
            "        index_q = self.wq_index(index_q_input)[0].view(\n"
            "            -1, self.index_num_heads, self.index_head_dim\n"
            "        )\n",
            "    def forward(\n"
            "        self,\n"
            "        hidden_states: torch.Tensor,\n"
            "        index_q_input: torch.Tensor | None,\n"
            "        positions: torch.Tensor | None = None,\n"
            "        rotary_emb: nn.Module | None = None,\n"
            f"        precomp_index_q: torch.Tensor | None = None,  # {MARKER}\n"
            "    ) -> torch.Tensor:\n"
            "        if index_q_input is None:\n"
            "            # q_lora_rank is None: MultiHeadLatentAttention.forward_native\n"
            "            # passes q_c=None, so the indexer query reads hidden_states.\n"
            "            index_q_input = hidden_states\n"
            "        # A ShardQ step scores this rank's rows only: project and quantize the\n"
            "        # query of just those (the op detects the compact query).\n"
            "        rows = self._shardq_indexer_rows() if self.use_fused_k_insert else None\n"
            f"        if precomp_index_q is not None:  # {MARKER}\n"
            "            _iq_src = precomp_index_q[rows] if rows is not None else precomp_index_q\n"
            "            index_q = _iq_src.view(-1, self.index_num_heads, self.index_head_dim)\n"
            "        else:\n"
            "            if rows is not None:\n"
            "                index_q_input = index_q_input[rows]\n"
            "            index_q = self.wq_index(index_q_input)[0].view(\n"
            "                -1, self.index_num_heads, self.index_head_dim\n"
            "            )\n",
        ),
        (
            "guard pack_projections against _exl3 linears",
            "        if not all(\n"
            "            isinstance(linear.quant_method, UnquantizedLinearMethod)\n"
            "            for linears in groups\n"
            "            for linear in linears\n"
            "        ):\n"
            "            return\n",
            f"        # {MARKER}: never concatenate empty BF16 placeholder weights of EXL3 linears\n"
            "        if not all(\n"
            "            isinstance(linear.quant_method, UnquantizedLinearMethod)\n"
            "            and not hasattr(linear, '_exl3')\n"
            "            and not hasattr(linear, '_exl3_pending')\n"
            "            for linears in groups\n"
            "            for linear in linears\n"
            "        ):\n"
            "            return\n",
        ),
        (
            "guard DSA gemm_rs_ar against _exl3 o_proj (unpacked path)",
            "        if self._packed is None:\n"
            "            # [vllm-moet r4] Route o_proj through fused GEMM-RS/AR when M >= 128.\n"
            "            if self.gemm_rs_ar is not None and self.gemm_rs_ar.should_run(hidden_states):\n",
            "        if self._packed is None:\n"
            "            # [vllm-moet r4] Route o_proj through fused GEMM-RS/AR when M >= 128.\n"
            f"            if self.gemm_rs_ar is not None and not hasattr(self.o_proj, '_exl3') and self.gemm_rs_ar.should_run(hidden_states):  # {MARKER}\n",
        ),
    ]


def edits_mla_py() -> list[tuple[str, str, str]]:
    return [
        (
            "import optional k31_exl3_linear_sm103 in mla.py",
            "from vllm.models.common.ops import fused_q_kv_rmsnorm\n"
            "from vllm.platforms import current_platform\n",
            "from vllm.models.common.ops import fused_q_kv_rmsnorm\n"
            "from vllm.platforms import current_platform\n"
            + IMPORT_LINEAR,
        ),
        (
            "wire Group A (fused_qkv_a_proj + g_proj) dual launch in mla.py",
            "        q_c = None\n"
            "        kv_lora = None\n"
            "\n"
            "        if self.q_lora_rank is not None:\n"
            "            assert self.fused_qkv_a_proj is not None, (\n"
            '                "fused_qkv_a_proj is required when q_lora_rank is not None"\n'
            "            )\n"
            "            assert self.q_a_layernorm is not None, (\n"
            '                "q_a_layernorm is required when q_lora_rank is not None"\n'
            "            )\n"
            "            assert self.q_b_proj is not None, (\n"
            '                "q_b_proj is required when q_lora_rank is not None"\n'
            "            )\n"
            "\n"
            "            qkv_lora = self.fused_qkv_a_proj(hidden_states)[0]\n",
            "        q_c = None\n"
            "        kv_lora = None\n"
            f"        _precomp_g = None  # {MARKER}\n"
            f"        _precomp_index_q = None  # {MARKER}\n"
            "\n"
            "        if self.q_lora_rank is not None:\n"
            "            assert self.fused_qkv_a_proj is not None, (\n"
            '                "fused_qkv_a_proj is required when q_lora_rank is not None"\n'
            "            )\n"
            "            assert self.q_a_layernorm is not None, (\n"
            '                "q_a_layernorm is required when q_lora_rank is not None"\n'
            "            )\n"
            "            assert self.q_b_proj is not None, (\n"
            '                "q_b_proj is required when q_lora_rank is not None"\n'
            "            )\n"
            "\n"
            "            if (\n"
            "                self.g_proj is not None\n"
            "                and _k31_exl3 is not None\n"
            "                and _k31_exl3.can_exl3_dual(self.fused_qkv_a_proj, self.g_proj, hidden_states)\n"
            "            ):\n"
            "                qkv_lora, _precomp_g = _k31_exl3.exl3_apply_dual(\n"
            "                    self.fused_qkv_a_proj, self.g_proj, hidden_states\n"
            "                )\n"
            "            else:\n"
            "                qkv_lora = self.fused_qkv_a_proj(hidden_states)[0]\n",
        ),
        (
            "wire Group B (q_b_proj + indexer.wq_index) dual launch in mla.py",
            "        q = q_proj_layer(q_proj_input)[0]\n",
            "        if (\n"
            "            not self.dcp_q_replicate\n"
            "            and self.indexer is not None\n"
            "            and self.is_sparse\n"
            "            and not self.skip_topk\n"
            '            and hasattr(self.indexer, "wq_index")\n'
            "            and _k31_exl3 is not None\n"
            "            and _k31_exl3.can_exl3_dual(q_proj_layer, self.indexer.wq_index, q_proj_input)\n"
            f"        ):  # {MARKER}\n"
            "            q, _precomp_index_q = _k31_exl3.exl3_apply_dual(\n"
            "                q_proj_layer, self.indexer.wq_index, q_proj_input\n"
            "            )\n"
            "        else:\n"
            "            q = q_proj_layer(q_proj_input)[0]\n",
        ),
        (
            "forward precomp_index_q to DSA indexer in mla.py",
            "        if self.indexer and self.is_sparse and not self.skip_topk:\n"
            "            self.indexer(hidden_states, q_c, positions, self.indexer_rope_emb)\n",
            "        if self.indexer and self.is_sparse and not self.skip_topk:\n"
            f"            if _precomp_index_q is not None:  # {MARKER}\n"
            "                self.indexer(hidden_states, q_c, positions, self.indexer_rope_emb, precomp_index_q=_precomp_index_q)\n"
            "            else:\n"
            "                self.indexer(hidden_states, q_c, positions, self.indexer_rope_emb)\n",
        ),
        (
            "reuse _precomp_g at g_proj gate in mla.py",
            "        if self.g_proj is not None:\n"
            "            attn_out = attn_out * self.g_proj(hidden_states)[0].sigmoid()\n",
            "        if self.g_proj is not None:\n"
            f"            _g_out = _precomp_g if _precomp_g is not None else self.g_proj(hidden_states)[0]  # {MARKER}\n"
            "            attn_out = attn_out * _g_out.sigmoid()\n",
        ),
    ]


def edits_kimi_model_py() -> list[tuple[str, str, str]]:
    return [
        (
            "import optional k31_exl3_linear_sm103 & k31_exl3_moe_runtime_sm103 + TP collectives in model.py",
            "from vllm.distributed import (\n"
            "    get_ep_group,\n"
            "    get_pp_group,\n"
            "    get_tensor_model_parallel_world_size,\n"
            ")\n",
            "from vllm.distributed import (\n"
            "    get_ep_group,\n"
            "    get_pp_group,\n"
            "    get_tensor_model_parallel_rank,\n"
            "    get_tensor_model_parallel_world_size,\n"
            "    tensor_model_parallel_all_gather,\n"
            "    tensor_model_parallel_all_reduce,\n"
            ")\n"
            + IMPORT_LINEAR
            + IMPORT_MOE,
        ),
        (
            "import ColumnParallelLinear in model.py",
            "from vllm.model_executor.layers.linear import (\n"
            "    MergedColumnParallelLinear,\n"
            "    ReplicatedLinear,\n"
            "    RowParallelLinear,\n"
            "    UnquantizedLinearMethod,\n"
            ")\n",
            "from vllm.model_executor.layers.linear import (\n"
            "    ColumnParallelLinear,\n"
            "    MergedColumnParallelLinear,\n"
            "    ReplicatedLinear,\n"
            "    RowParallelLinear,\n"
            "    UnquantizedLinearMethod,\n"
            ")\n",
        ),
        (
            "guard KimiRoutedOutputTransform against _exl3",
            "        if residual is not None and isinstance(\n"
            "            self.up_proj.quant_method, UnquantizedLinearMethod\n"
            "        ):\n",
            f"        # {MARKER}\n"
            "        if residual is not None and isinstance(\n"
            "            self.up_proj.quant_method, UnquantizedLinearMethod\n"
            "        ) and not hasattr(self.up_proj, '_exl3'):\n",
        ),
        (
            "TP8-shard routed_expert_down_proj & routed_expert_up_proj when EXL3 dense is enabled",
            "        if self.use_latent_moe:\n"
            "            self.routed_expert_down_proj = ReplicatedLinear(\n"
            "                hidden_size,\n"
            "                self.moe_hidden_size,\n"
            "                bias=False,\n"
            "                quant_config=quant_config,\n"
            '                prefix=f"{prefix}.routed_expert_down_proj",\n'
            "            )\n"
            "            self.routed_expert_norm = (\n"
            "                RMSNorm(self.moe_hidden_size, eps=config.rms_norm_eps)\n"
            "                if self.latent_moe_use_norm\n"
            "                else None\n"
            "            )\n"
            "            # Replicated up-proj: the full weight lives on every rank and\n"
            "            # produces the full hidden dim locally. This lets LatentMoERunner\n"
            "            # fuse the latent and shared reductions into a single all-reduce\n"
            "            # (concat the two partials, reduce once), then run the up-proj and\n"
            "            # shared add locally with no further collective.\n"
            "            self.routed_expert_up_proj = ReplicatedLinear(\n"
            "                self.moe_hidden_size,\n"
            "                hidden_size,\n"
            "                bias=False,\n"
            "                quant_config=quant_config,\n"
            '                prefix=f"{prefix}.routed_expert_up_proj",\n'
            "            )\n"
            "\n"
            "            self.routed_output_transform = KimiRoutedOutputTransform(\n"
            "                self.routed_expert_norm, self.routed_expert_up_proj\n"
            "            )\n",
            "        if self.use_latent_moe:\n"
            f"            # {MARKER}: match k31-exl3-6bpw TP8-sharded routed down (448/rank) & up (896/rank)\n"
            "            _shard_latent = (\n"
            "                _k31_exl3 is not None\n"
            "                and _k31_exl3.is_exl3_enabled()\n"
            "                and self.tp_size > 1\n"
            "                and self.shared_experts is not None\n"
            "                and not use_sequence_parallel\n"
            "                and not self.use_mega_moe\n"
            "                and (self.moe_hidden_size % self.tp_size == 0)\n"
            "                and (hidden_size % self.tp_size == 0)\n"
            "            )\n"
            "            self._shard_latent_down = _shard_latent\n"
            "            if _shard_latent:\n"
            "                self.routed_expert_down_proj = ColumnParallelLinear(\n"
            "                    hidden_size,\n"
            "                    self.moe_hidden_size,\n"
            "                    bias=False,\n"
            "                    gather_output=False,\n"
            "                    quant_config=quant_config,\n"
            '                    prefix=f"{prefix}.routed_expert_down_proj",\n'
            "                )\n"
            "            else:\n"
            "                self.routed_expert_down_proj = ReplicatedLinear(\n"
            "                    hidden_size,\n"
            "                    self.moe_hidden_size,\n"
            "                    bias=False,\n"
            "                    quant_config=quant_config,\n"
            '                    prefix=f"{prefix}.routed_expert_down_proj",\n'
            "                )\n"
            "            self.routed_expert_norm = (\n"
            "                RMSNorm(self.moe_hidden_size, eps=config.rms_norm_eps)\n"
            "                if self.latent_moe_use_norm\n"
            "                else None\n"
            "            )\n"
            "            if _shard_latent:\n"
            "                self.routed_expert_up_proj = ColumnParallelLinear(\n"
            "                    self.moe_hidden_size,\n"
            "                    hidden_size,\n"
            "                    bias=False,\n"
            "                    gather_output=False,\n"
            "                    quant_config=quant_config,\n"
            '                    prefix=f"{prefix}.routed_expert_up_proj",\n'
            "                )\n"
            "            else:\n"
            "                self.routed_expert_up_proj = ReplicatedLinear(\n"
            "                    self.moe_hidden_size,\n"
            "                    hidden_size,\n"
            "                    bias=False,\n"
            "                    quant_config=quant_config,\n"
            '                    prefix=f"{prefix}.routed_expert_up_proj",\n'
            "                )\n"
            "\n"
            "            self.routed_output_transform = KimiRoutedOutputTransform(\n"
            "                self.routed_expert_norm, self.routed_expert_up_proj\n"
            "            )\n"
            "            self.routed_output_transform.row_sharded = _shard_latent\n",
        ),
        (
            "wire EXL3 scatter + B300 NVSwitch all-reduce in _maybe_overlap_router_and_down_proj",
            "        num_tokens = hidden_states.shape[0]\n"
            "        (router_output, topk_ids), (routed_hidden_states, _) = (\n"
            "            maybe_execute_in_parallel(\n"
            "                lambda: _router(hidden_states),\n"
            "                lambda: down_proj(hidden_states),\n"
            "                self._down_proj_events[0],\n"
            "                self._down_proj_events[1],\n"
            "                self._down_proj_stream\n"
            "                if num_tokens <= _ROUTED_DOWN_PROJ_STREAM_TOKEN_THRESHOLD\n"
            "                else None,\n"
            "            )\n"
            "        )\n"
            "        return routed_hidden_states, router_output, topk_ids\n",
            "        num_tokens = hidden_states.shape[0]\n"
            f"        if getattr(self, '_shard_latent_down', False):  # {MARKER}\n"
            "            if (\n"
            "                _k31_exl3 is not None\n"
            "                and hasattr(down_proj, '_exl3')\n"
            "                and 1 <= num_tokens <= _k31_exl3.EXL3_GEMV_MAX_T\n"
            "                and hidden_states.dtype == torch.bfloat16\n"
            "            ):\n"
            "                _tp_rank = get_tensor_model_parallel_rank()\n"
            "                _tp_size = self.tp_size\n"
            "                (router_output, topk_ids), _down_partial = maybe_execute_in_parallel(\n"
            "                    lambda: _router(hidden_states),\n"
            "                    lambda: _k31_exl3.exl3_scatter(down_proj, hidden_states, _tp_rank, _tp_size),\n"
            "                    self._down_proj_events[0],\n"
            "                    self._down_proj_events[1],\n"
            "                    self._down_proj_stream,\n"
            "                )\n"
            "                # Native B300 NVSwitch FlashInfer mnnvl AllReduce (zero PCIe IPC / Hypercube!)\n"
            "                routed_hidden_states = tensor_model_parallel_all_reduce(_down_partial)\n"
            "                return routed_hidden_states, router_output, topk_ids\n"
            "            (router_output, topk_ids), (_local_down, _) = maybe_execute_in_parallel(\n"
            "                lambda: _router(hidden_states),\n"
            "                lambda: down_proj(hidden_states),\n"
            "                self._down_proj_events[0],\n"
            "                self._down_proj_events[1],\n"
            "                self._down_proj_stream\n"
            "                if num_tokens <= _ROUTED_DOWN_PROJ_STREAM_TOKEN_THRESHOLD\n"
            "                else None,\n"
            "            )\n"
            "            routed_hidden_states = tensor_model_parallel_all_gather(_local_down, dim=-1)\n"
            "            return routed_hidden_states, router_output, topk_ids\n"
            "        (router_output, topk_ids), (routed_hidden_states, _) = (\n"
            "            maybe_execute_in_parallel(\n"
            "                lambda: _router(hidden_states),\n"
            "                lambda: down_proj(hidden_states),\n"
            "                self._down_proj_events[0],\n"
            "                self._down_proj_events[1],\n"
            "                self._down_proj_stream\n"
            "                if num_tokens <= _ROUTED_DOWN_PROJ_STREAM_TOKEN_THRESHOLD\n"
            "                else None,\n"
            "            )\n"
            "        )\n"
            "        return routed_hidden_states, router_output, topk_ids\n",
        ),
        (
            "guard build_specialized_decode against EXL3 active (clear fail-fast)",
            "    def build_specialized_decode(self) -> None:\n"
            "        from .specialized_decode.runtime.decode import SpecializedDecode\n",
            "    def build_specialized_decode(self) -> None:\n"
            f"        # {MARKER}: CuTeDSL SpecializedDecode reads raw BF16/MXFP4 weights; EXL3 uses FULL CG path\n"
            "        if (\n"
            "            (_k31_exl3 is not None and _k31_exl3.is_exl3_enabled())\n"
            "            or (_k31_exl3_moe is not None and _k31_exl3_moe.is_exl3_moe_enabled())\n"
            "        ):\n"
            "            raise RuntimeError(\n"
            "                'DECODE_BACKEND=latency_specialized is incompatible with VLLM_MOET_K31_EXL3 / '\n"
            "                'VLLM_MOET_K31_EXL3_MOE_DIR (SpecializedDecode reads raw BF16/MXFP4 tensors). '\n"
            "                'Use default decode backend with FULL CUDA Graphs (VLLM_MOET_DRAFT_GQA_SPECIALIZED=1 is supported).'\n"
            "            )\n"
            "        from .specialized_decode.runtime.decode import SpecializedDecode\n",
        ),
    ]


def edits_latent_moe_runner_py() -> list[tuple[str, str, str]]:
    return [
        (
            "import optional k31_exl3_linear_sm103 & k31_exl3_moe_runtime_sm103 in latent_moe_runner.py",
            "import torch\n",
            "import torch\n" + IMPORT_LINEAR + IMPORT_MOE,
        ),
        (
            "disable BF16 tcgen05 tail fusion when EXL3 up_proj or EXL3 MoE is active",
            "        self.enable_k3_latent_moe_tail_fusion = (\n"
            "            current_platform.is_cuda()\n"
            "            and current_platform.is_device_capability_family(100)\n"
            "        )\n",
            f"        # {MARKER}: disable BF16 tcgen05 tail fusion when EXL3 up_proj or EXL3 MoE is active\n"
            "        _exl3_up = (\n"
            "            self.routed_output_transform is not None\n"
            "            and (\n"
            "                getattr(self.routed_output_transform, 'row_sharded', False)\n"
            "                or hasattr(self.routed_output_transform.up_proj, '_exl3')\n"
            "                or hasattr(self.routed_output_transform.up_proj, '_exl3_pending')\n"
            "            )\n"
            "        )\n"
            "        _exl3_moe = _k31_exl3_moe is not None and _k31_exl3_moe.is_exl3_moe_enabled()\n"
            "        self.enable_k3_latent_moe_tail_fusion = (\n"
            "            current_platform.is_cuda()\n"
            "            and current_platform.is_device_capability_family(100)\n"
            "            and not _exl3_up\n"
            "            and not _exl3_moe\n"
            "        )\n",
        ),
        (
            "route row_sharded / EXL3 up_proj to COLUMN_PARALLEL tail tier",
            "        # tier 0\n"
            "        if self.enable_k3_latent_moe_tail_fusion and (\n",
            f"        # {MARKER}: sharded EXL3 up_proj always uses COLUMN_PARALLEL tail + NVSwitch AR\n"
            "        if getattr(self.routed_output_transform, 'row_sharded', False) or (\n"
            "            self.routed_output_transform is not None\n"
            "            and hasattr(self.routed_output_transform.up_proj, '_exl3')\n"
            "        ):\n"
            "            return LatentTailTier.COLUMN_PARALLEL\n"
            "        # tier 0\n"
            "        if self.enable_k3_latent_moe_tail_fusion and (\n",
        ),
        (
            "use exl3_addmm in _shard_up_proj_tail",
            "        weight = transform.up_proj.weight\n"
            "        shard_size = weight.shape[0] // self.moe_config.tp_size\n"
            "        shard_start = get_tensor_model_parallel_rank() * shard_size\n"
            "\n"
            "        # column-parallel\n"
            "        up_proj_shard = weight.narrow(0, shard_start, shard_size)\n"
            "        hidden_shard = shared_output.narrow(-1, shard_start, shard_size)\n"
            "\n"
            "        # hidden_shard += latent @ up_proj_shard.T, accumulated in the GEMM's\n"
            "        # beta-add epilogue so folding in the shared partial costs no kernel.\n"
            "        hidden_shard.addmm_(latent, up_proj_shard.t())\n",
            f"        # {MARKER}: EXL3 6-bpw addmm into shared_output shard + B300 NVSwitch AllReduce\n"
            "        if _k31_exl3 is not None and hasattr(transform.up_proj, '_exl3'):\n"
            "            _orig_m = transform.up_proj._exl3['orig_m']\n"
            "            shard_start = get_tensor_model_parallel_rank() * _orig_m\n"
            "            hidden_shard = shared_output.narrow(-1, shard_start, _orig_m)\n"
            "            _k31_exl3.exl3_addmm(transform.up_proj, hidden_shard, latent)\n"
            "            return self._maybe_reduce_final_output(\n"
            "                shared_output, trunc_size, output_is_reduced=False\n"
            "            )\n"
            "        weight = transform.up_proj.weight\n"
            "        _presharded = bool(getattr(transform, 'row_sharded', False))\n"
            "        shard_size = weight.shape[0] if _presharded else (weight.shape[0] // self.moe_config.tp_size)\n"
            "        shard_start = get_tensor_model_parallel_rank() * shard_size\n"
            "\n"
            "        # column-parallel\n"
            "        up_proj_shard = weight if _presharded else weight.narrow(0, shard_start, shard_size)\n"
            "        hidden_shard = shared_output.narrow(-1, shard_start, shard_size)\n"
            "\n"
            "        # hidden_shard += latent @ up_proj_shard.T, accumulated in the GEMM's\n"
            "        # beta-add epilogue so folding in the shared partial costs no kernel.\n"
            "        hidden_shard.addmm_(latent, up_proj_shard.t())\n",
        ),
    ]


def edits_mxfp4_py() -> list[tuple[str, str, str]]:
    return [
        (
            "import optional k31_exl3_moe_runtime_sm103 in mxfp4.py",
            "import torch\n",
            "import torch\n" + IMPORT_MOE,
        ),
        (
            "detect 100%-GPU-resident SM103a EXL3 MoE in Mxfp4MoEMethod.__init__",
            "        else:\n"
            "            self.mxfp4_backend, self.experts_cls = select_deepseek_v4_mxfp4_moe_backend(\n"
            "                moe\n"
            "            )\n",
            "        else:\n"
            f"            # {MARKER}: 100% GPU-resident B300 SM103a EXL3 MoE (ZERO CPU hybrid!)\n"
            "            self._exl3_moe_enabled = False\n"
            "            self._exl3_moe_all_resident = False\n"
            "            if (\n"
            "                _k31_exl3_moe is not None\n"
            "                and _k31_exl3_moe.is_exl3_moe_enabled()\n"
            "                and _k31_exl3_moe.is_target_k31_moe_geometry(\n"
            "                    moe.num_experts, moe.hidden_dim, moe.intermediate_size_per_partition\n"
            "                )\n"
            "            ):\n"
            "                _plan1 = _k31_exl3_moe.inspect_layer_for_vllm(\n"
            "                    'language_model.model.layers.1.block_sparse_moe.experts', moe.tp_rank\n"
            "                )\n"
            "                self._exl3_moe_enabled = True\n"
            "                self._exl3_moe_all_resident = bool(_plan1 and _plan1['all_resident'])\n"
            "                if self._exl3_moe_all_resident:\n"
            "                    self.mxfp4_backend = Mxfp4MoeBackend.NONE\n"
            "                    self.experts_cls = None\n"
            "                else:\n"
            "                    # Partial pack (e.g. m3d_573 573/896): keep missing cold experts 100% GPU-resident\n"
            "                    # in modular B300 FlashInfer TRT-LLM FP8xFP4 (SITU=True, monolithic=False, expert_map!)\n"
            "                    self.mxfp4_backend = Mxfp4MoeBackend.FLASHINFER_TRTLLM_MXFP4_MXFP8\n"
            "                    _mod_clses = [c for c in backend_to_kernel_cls(self.mxfp4_backend) if not c.is_monolithic()]\n"
            "                    self.experts_cls = _mod_clses[0] if _mod_clses else backend_to_kernel_cls(self.mxfp4_backend)[-1]\n"
            "            else:\n"
            "                self.mxfp4_backend, self.experts_cls = select_deepseek_v4_mxfp4_moe_backend(\n"
            "                    moe\n"
            "                )\n",
        ),
        (
            "zero-alloc create_weights for all-resident EXL3 MoE (saves 168.4 GiB/GPU MXFP4!)",
            "        self.num_experts = num_experts\n"
            "        weight_dtype = torch.uint8\n"
            "        scale_dtype = torch.uint8\n"
            "        mxfp4_block = 32\n"
            "\n"
            "        layer.params_dtype = params_dtype\n"
            "        layer.num_experts = num_experts\n"
            "        self.intermediate_size = intermediate_size_per_partition\n"
            "        self.hidden_size = hidden_size\n"
            '        weight_loader = extra_weight_attrs.pop("weight_loader")\n',
            "        self.num_experts = num_experts\n"
            "        weight_dtype = torch.uint8\n"
            "        scale_dtype = torch.uint8\n"
            "        mxfp4_block = 32\n"
            "\n"
            "        layer.params_dtype = params_dtype\n"
            "        layer.num_experts = num_experts\n"
            "        self.intermediate_size = intermediate_size_per_partition\n"
            "        self.hidden_size = hidden_size\n"
            '        weight_loader = extra_weight_attrs.pop("weight_loader")\n'
            f"        # {MARKER}: zero-alloc MXFP4 weights when all 896 experts load from .exl3 onto B300 HBM3e!\n"
            "        if getattr(self, '_exl3_moe_enabled', False) and _k31_exl3_moe is not None:\n"
            "            _prefix = getattr(layer, 'layer_name', '') or getattr(layer, 'prefix', '')\n"
            "            _lp = _k31_exl3_moe.inspect_layer_for_vllm(_prefix, self.moe.tp_rank)\n"
            "            if _lp is not None and _lp['all_resident']:\n"
            "                def _noop_moe_loader(param, loaded_weight, weight_name, shard_id, expert_id, return_success=False):\n"
            "                    return True if return_success else None\n"
            "                for _pname in ('w13_weight', 'w13_weight_scale', 'w2_weight', 'w2_weight_scale'):\n"
            "                    _p = torch.nn.Parameter(torch.empty((0,), dtype=weight_dtype), requires_grad=False)\n"
            "                    layer.register_parameter(_pname, _p)\n"
            "                    set_weight_attrs(_p, extra_weight_attrs)\n"
            "                    set_weight_attrs(_p, {'weight_loader': _noop_moe_loader})\n"
            "                layer._exl3_moe_prefix = _prefix\n"
            "                layer._exl3_moe_all_resident = True\n"
            "                return\n"
            "            if _lp is not None:\n"
            "                # Partial pack (e.g. m3d_573 573/896): allocate ONLY N_cold missing MXFP4 experts on B300 HBM3e!\n"
            "                # Saves ~107.7 GiB/GPU vs duplicating all 896 MXFP4 experts while staying 100% GPU-resident!\n"
            "                _cold_ids = [int(e) for e in _lp['cold_ids']]\n"
            "                _cold_map = {e: s for s, e in enumerate(_cold_ids)}\n"
            "                layer._exl3_moe_prefix = _prefix\n"
            "                layer._exl3_moe_all_resident = False\n"
            "                layer._exl3_cold_ids = _cold_ids\n"
            "                layer._map_global_expert_id_to_local_expert_id = lambda _eid, _cm=_cold_map: _cm.get(int(_eid), -1)\n"
            "                num_experts = max(1, len(_cold_ids))\n"
            "                self.num_experts = num_experts\n"
            "                layer.local_num_experts = num_experts\n",
        ),
        (
            "load 100%-GPU-resident SM103a EXL3 arenas in Mxfp4MoEMethod.process_weights_after_loading",
            "    def process_weights_after_loading(self, layer: RoutedExperts) -> None:\n"
            "        if self.mxfp4_backend == Mxfp4MoeBackend.NONE:\n"
            "            return\n",
            "    def process_weights_after_loading(self, layer: RoutedExperts) -> None:\n"
            f"        # {MARKER}: load all 896 (or resident) EXL3 experts onto B300 HBM3e\n"
            "        if getattr(self, '_exl3_moe_enabled', False) and _k31_exl3_moe is not None:\n"
            "            _prefix = getattr(layer, '_exl3_moe_prefix', '') or getattr(layer, 'layer_name', '')\n"
            "            _dev = layer.w13_weight.device\n"
            "            if _dev.type != 'cuda':\n"
            "                _dev = torch.device(f'cuda:{torch.cuda.current_device()}')\n"
            "            _li, _st = _k31_exl3_moe.load_layer_for_vllm(_prefix, self.moe.tp_rank, _dev)\n"
            "            layer._exl3_moe_li = _li\n"
            "            layer._exl3_moe_all_resident = _st.all_resident\n"
            "            if _st.all_resident:\n"
            "                return\n"
            "            # Partial pack: build GPU-resident int32 expert_map LUT (-1 skips EXL3, 0..N_cold-1 runs GPU MXFP4)\n"
            "            _cold_ids = getattr(layer, '_exl3_cold_ids', _st.cold_ids)\n"
            "            _lut = torch.full((_st.E,), -1, dtype=torch.int32, device=_dev)\n"
            "            if _cold_ids:\n"
            "                _lut[torch.tensor(_cold_ids, dtype=torch.long, device=_dev)] = torch.arange(\n"
            "                    len(_cold_ids), dtype=torch.int32, device=_dev\n"
            "                )\n"
            "            layer._exl3_cold_slot_lut = _lut\n"
            "        if self.mxfp4_backend == Mxfp4MoeBackend.NONE:\n"
            "            return\n",
        ),
        (
            "dispatch zero-miss all-resident SM103a EXL3 MoE in Mxfp4MoEMethod.apply",
            "            swiglu_limit=swiglu_limit,\n"
            "            layer=layer,\n"
            "        )\n"
            "\n"
            "    def apply(\n"
            "        self,\n"
            "        layer: RoutedExperts,\n"
            "        x: torch.Tensor,\n"
            "        topk_weights: torch.Tensor,\n"
            "        topk_ids: torch.Tensor,\n"
            "        shared_experts: SharedExperts | None,\n"
            "        shared_experts_input: torch.Tensor | None,\n"
            "    ) -> torch.Tensor | UnfinalizedMoEOutput:\n"
            "        assert not self.is_monolithic\n"
            "        assert self.moe_kernel is not None\n",
            "            swiglu_limit=swiglu_limit,\n"
            "            layer=layer,\n"
            "        )\n"
            "\n"
            "    def apply(\n"
            "        self,\n"
            "        layer: RoutedExperts,\n"
            "        x: torch.Tensor,\n"
            "        topk_weights: torch.Tensor,\n"
            "        topk_ids: torch.Tensor,\n"
            "        shared_experts: SharedExperts | None,\n"
            "        shared_experts_input: torch.Tensor | None,\n"
            "    ) -> torch.Tensor | UnfinalizedMoEOutput:\n"
            f"        # {MARKER}: 100% GPU-resident SM103a EXL3 MoE (zero-miss fast path when all_resident=True!)\n"
            "        if hasattr(layer, '_exl3_moe_li') and _k31_exl3_moe is not None:\n"
            "            _rt = _k31_exl3_moe.get_runtime()\n"
            "            _out = _rt.forward_b300(layer._exl3_moe_li, x, topk_ids, topk_weights)\n"
            "            if getattr(layer, '_exl3_moe_all_resident', False):\n"
            "                return _out\n"
            "            # Partial pack fallback (e.g. real m3d_573 573/896): remap cold global IDs -> [0..N_cold-1],\n"
            "            # map EXL3 experts -> sentinel >= N_cold with weight 0 so TrtLlmMxfp4ExpertsModular skips them!\n"
            "            _cslot = layer._exl3_cold_slot_lut[topk_ids.to(torch.int64).clamp(0, layer.global_num_experts - 1)]\n"
            "            _is_cold = _cslot >= 0\n"
            "            _cold_ids = torch.where(_is_cold, _cslot, _cslot.new_full((), layer.global_num_experts - 1)).to(topk_ids.dtype)\n"
            "            _cold_w = torch.where(_is_cold, topk_weights, torch.zeros_like(topk_weights))\n"
            "            _cold_out = self.moe_kernel.apply(\n"
            "                hidden_states=x,\n"
            "                w1=triton_weight(layer, 'w13_weight'),\n"
            "                w2=triton_weight(layer, 'w2_weight'),\n"
            "                topk_weights=_cold_w,\n"
            "                topk_ids=_cold_ids,\n"
            "                activation=layer.activation,\n"
            "                global_num_experts=layer.global_num_experts,\n"
            "                apply_router_weight_on_input=layer.apply_router_weight_on_input,\n"
            "                expert_map=None,\n"
            "                shared_experts=None,\n"
            "                shared_experts_input=None,\n"
            "            )\n"
            "            return _out + _cold_out\n"
            "        assert not self.is_monolithic\n"
            "        assert self.moe_kernel is not None\n",
        ),
    ]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--site", type=Path, default=None)
    ap.add_argument("--install-dir", type=Path, default=DEFAULT_INSTALL_DIR)
    ap.add_argument("--src-dir", type=Path, default=HERE)
    ap.add_argument("--max-jobs", type=int, default=8)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--no-build", action="store_true")
    args = ap.parse_args(argv)

    if args.site is None:
        import vllm
        site = Path(vllm.__file__).resolve().parent.parent
    else:
        site = args.site
    vllm_root = site / "vllm"

    print(f"=== patch_vllm_k31_exl3_sm103 ({'CHECK' if args.check else 'APPLY'}) ===", flush=True)
    changed = install_sources_and_cubins(args.src_dir, args.install_dir, site, check=args.check)

    targets = [
        (vllm_root / "model_executor/layers/linear.py", edits_linear_py()),
        (vllm_root / "model_executor/model_loader/utils.py", edits_model_loader_utils_py()),
        (vllm_root / "models/kimi_k3/nvidia/low_latency_gemm.py", edits_low_latency_gemm_py()),
        (vllm_root / "models/kimi_k3/nvidia/kda.py", edits_kda_py()),
        (vllm_root / "models/kimi_k3/nvidia/dsa.py", edits_dsa_py()),
        (vllm_root / "model_executor/layers/mla.py", edits_mla_py()),
        (vllm_root / "models/kimi_k3/nvidia/model.py", edits_kimi_model_py()),
        (vllm_root / "models/kimi_k3/nvidia/latent_moe_runner.py", edits_latent_moe_runner_py()),
        (vllm_root / "model_executor/layers/quantization/mxfp4.py", edits_mxfp4_py()),
    ]
    for path, edits in targets:
        if _apply_edits(path, edits, check=args.check):
            changed = True

    if args.check:
        if changed:
            print("[CHECK-FAIL ] Unpatched sm_103a EXL3 files pending.", flush=True)
            return 1
        # Verify built .so artifacts if present
        moe_so = args.install_dir / "libk31_exl3_moe_sm103.so"
        x4c_so = args.install_dir / "libk31_exl3_x4c_bridge_sm103.so"
        lin_so = args.install_dir / "ext/k31_exl3_linear_sm103/k31_exl3_linear_sm103.so"
        if moe_so.is_file():
            audit_cuobjdump(moe_so, per_kernel_reg_limits={"k31_exl3_moe_up_act_k3k4_kernel": 64})
        if x4c_so.is_file():
            audit_cuobjdump(x4c_so)
            verify_no_libcuda_link(x4c_so)
        if lin_so.is_file():
            audit_cuobjdump(lin_so, per_kernel_reg_limits={"k_exl3_gemv_k6_fused1": 64})
            verify_no_libcuda_link(lin_so)
        print("[DONE ] patch_vllm_k31_exl3_sm103 --check PASSED.", flush=True)
        return 0

    for pyf in [p for p, _ in targets] + [
        args.install_dir / "k31_exl3_linear_sm103.py",
        args.install_dir / "k31_exl3_moe_runtime_sm103.py",
    ]:
        py_compile.compile(str(pyf), doraise=True)
    print("[ok   ] py_compile passed on all modified/installed Python files", flush=True)

    if not args.no_build:
        build_sm103a_extensions(args.install_dir, max_jobs=args.max_jobs)

    print(f"[DONE ] patch_vllm_k31_exl3_sm103 completed cleanly (changed={changed}).", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
