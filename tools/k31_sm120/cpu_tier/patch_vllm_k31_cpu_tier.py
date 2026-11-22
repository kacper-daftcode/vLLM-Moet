#!/usr/bin/env python3
"""The CPU expert tier of the Kimi-K3.1-Pro hybrid in vLLM's b12x MoE path, as an idempotent patcher for a serving
image (the DeepSeek-V4.1 hybrid's tools/dsv41_5090/cpu_tier/patch_vllm_moe_cpu_tier.py for this model).

    python3 patch_vllm_k31_cpu_tier.py [--site DIR] [--install-dir /opt/vllm-moet/k31] [--arch znver4] [--check]
                                       [--no-ext]

THE PATCHED SERVER HAS NOT BEEN STARTED. Without a GPU, in the serving image (vLLM f5d93296 with FlashInfer 0.7.3;
../g1/preflight_no_gpu.sh): the anchors match the image's files, the install step builds the host libraries and the
extension with the image's compilers and torch, and the patched vLLM modules and the runtime import.

1. Applies the two FlashInfer patches of ../b12x_compact_situ: patch_flashinfer_b12x_compact_situ.py (SiTU in b12x's
   compact W4A8 micro path; the tier's publish and inject kernels run around the launcher, not inside it) and
   patch_flashinfer_b12x_situ_dynamic.py (the dynamic SiTU kernel's constructor: b12x's own path, which the calls
   above 8 tokens take, cannot be built without it).
2. Installs the runtime: <install-dir>/cpu_tier (vllm_moet_k31_cpu_tier.py, cpu_tier.py, cpu_tier_gpu.py,
   slot_policy.py, placement_manager.py, k31_step_profile.py, the extension's sources) and <install-dir>/cpu_moe (the kernel's sources and
   Python), builds libcpu_tier_k31_tp{8,4}.so with this machine's compiler and, unless --no-ext, the torch extension
   for both geometries (so that the TP rank processes only load it); a .pth file makes the runtime importable.
3. Patches, with markers:
   - vllm/model_executor/layers/quantization/mxfp4.py: Mxfp4MoEMethod.create_weights asks the tier how many expert
     rows a layer gets (store mode: the resident and spare slots; the layer's loader maps experts to slots).
   - vllm/model_executor/layers/fused_moe/b12x.py: process_weights_after_loading hands the layer's experts to the
     tier (the records, the resident rows back for prepare_weights); apply() gives a hybrid layer's calls of up to 8
     tokens to the tier's compact SiTU launch and remaps the ids of larger calls, whose missing experts the tier
     adds afterwards; warmup_launches() compiles the compact SiTU kernels for the decode token counts.
   - vllm/v1/worker/gpu/model_runner.py: execute_model wrapped with the placement manager's before / after hooks
     for every live forward (graph replays included, dummy and profile runs excluded).
Everything is inert unless VLLM_MOET_K31_CPU_TIER=1 (the environment: vllm_moet_k31_cpu_tier.py's docstring).
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SITE = Path("/usr/local/lib/python3.12/dist-packages")
MARK = "[vllm-moet] k31 cpu tier"
MOD = "vllm_moet_k31_cpu_tier"

FILES_TIER = ["vllm_moet_k31_cpu_tier.py", "cpu_tier.py", "cpu_tier_gpu.py", "slot_policy.py", "placement_manager.py",
              "k31_step_profile.py",
              "cpu_tier_cuda.cu", "cpu_tier_abi.h", "cpu_tier.cpp", "build.sh",
              "cuda_host_emu.py", "cuda_host_emu.h"]   # the last two: cpu_tier_gpu's kernels on a CPU device (tests)
FILES_MOE = ["k31_mxfp4.py", "k31_b12x.py", "cpu_moe_k31.cpp"]

IMPORT_NEW = (f"# {MARK}\n"
              "try:\n"
              f"    import {MOD} as _moet_k31\n"
              "except ImportError:  # the runtime is not installed\n"
              "    _moet_k31 = None\n")
ON = "_moet_k31 is not None and _moet_k31.ENABLED"

# ---- vllm b12x.py -----------------------------------------------------------------------------------------------
B12X_IMPORT_OLD = "import vllm.model_executor.layers.fused_moe.modular_kernel as mk\n"
B12X_IMPORT_NEW = B12X_IMPORT_OLD + IMPORT_NEW
B12X_PREP_OLD = ("        self._refresh_quant_config(layer)\n"
                 "        prepared = self._prepare_experts(\n"
                 "            w1=layer.w13_weight,\n"
                 "            w2=layer.w2_weight,\n")
B12X_PREP_NEW = ("        self._refresh_quant_config(layer)\n"
                 f"        # {MARK}: b12x prepares the resident slots; the other experts live in the tier's store\n"
                 "        _moet_w1, _moet_w2 = layer.w13_weight, layer.w2_weight\n"
                 "        _moet_sub = (_moet_k31.on_process_weights(self, layer, layer.w13_weight, layer.w2_weight,\n"
                 "                                                  self.w1_scale, self.w2_scale)\n"
                 f"                     if {ON} else None)\n"
                 "        if _moet_sub is not None:\n"
                 "            _moet_w1, _moet_w2, self.quant_config._w1.scale, self.quant_config._w2.scale = _moet_sub\n"
                 "        prepared = self._prepare_experts(\n"
                 "            w1=_moet_w1,\n"
                 "            w2=_moet_w2,\n")
B12X_APPLY_OLD = ("        prepared = self._prepared()\n"
                  "        topk_ids = _normalize_topk_ids(topk_ids)\n"
                  "        topk_weights = _normalize_topk_weights(topk_weights)\n")
B12X_APPLY_NEW = (B12X_APPLY_OLD +
                  f"        if {ON}:  # {MARK}\n"
                  "            # a hybrid layer's decode call: the compact SiTU launch with the CPU tier's pairs\n"
                  "            if _moet_k31.apply_compact(self, hidden_states, topk_ids, topk_weights, output):\n"
                  "                return\n"
                  "            # any other call of a hybrid layer: slot ids for the planned run (missing pairs -1)\n"
                  "            topk_ids = _moet_k31.on_apply(self, hidden_states, topk_ids, topk_weights)\n")
B12X_APPLY_END_OLD = ("            output=output,\n"
                      "            unit_scale_contract=self._quant_mode == \"w4a16\",\n"
                      "        )\n"
                      "\n"
                      "    def moe_sum(")
B12X_APPLY_END_NEW = ("            output=output,\n"
                      "            unit_scale_contract=self._quant_mode == \"w4a16\",\n"
                      "        )\n"
                      f"        if {ON}:  # {MARK}: the call's missing experts, streamed\n"
                      "            _moet_k31.on_apply_end(self, hidden_states, topk_weights, output, _run_b12x_moe_plan, _b12x_scratch_nbytes)\n"
                      "\n"
                      "    def moe_sum(")
B12X_WARM_OLD = ("        return len(launch_tokens)\n"
                 "\n"
                 "    def workspace_shapes(")
B12X_WARM_NEW = (f"        if {ON}:  # {MARK}: the compact SiTU kernels of the decode token counts\n"
                 "            _moet_k31.on_warmup(self, layer, token_counts)\n"
                 "        return len(launch_tokens)\n"
                 "\n"
                 "    def workspace_shapes(")

# ---- mxfp4.py: Mxfp4MoEMethod.create_weights ------------------------------------------------------------------------
MX_IMPORT_OLD = "from vllm.logger import init_logger\n"
MX_IMPORT_NEW = MX_IMPORT_OLD + IMPORT_NEW
MX_CREATE_OLD = ("        return mxfp4_weight_loader\n"
                 "\n"
                 "    def create_weights(\n"
                 "        self,\n"
                 "        layer: RoutedExperts,\n"
                 "        num_experts: int,\n"
                 "        hidden_size: int,\n"
                 "        intermediate_size_per_partition: int,\n"
                 "        params_dtype: torch.dtype,\n"
                 "        **extra_weight_attrs,\n"
                 "    ):\n"
                 "        self.num_experts = num_experts\n")
MX_CREATE_NEW = ("        return mxfp4_weight_loader\n"
                 "\n"
                 "    def create_weights(\n"
                 "        self,\n"
                 "        layer: RoutedExperts,\n"
                 "        num_experts: int,\n"
                 "        hidden_size: int,\n"
                 "        intermediate_size_per_partition: int,\n"
                 "        params_dtype: torch.dtype,\n"
                 "        **extra_weight_attrs,\n"
                 "    ):\n"
                 f"        if {ON}:  # {MARK}: the resident and spare slots only\n"
                 "            num_experts = _moet_k31.on_create_weights(layer, num_experts, hidden_size,\n"
                 "                                                      intermediate_size_per_partition)\n"
                 "        self.num_experts = num_experts\n")

# ---- model_runner.py (vllm/v1/worker/gpu/model_runner.py) -----------------------------------------------------------
RUNNER_TAIL = ("\n\n# " + MARK + ": the placement manager's hooks around a live step (not dummy / profile runs; graph\n"
               "# capture does not go through execute_model)\n"
               "try:\n"
               f"    import {MOD} as _moet_k31\n"
               "except ImportError:\n"
               "    _moet_k31 = None\n"
               f"if {ON}:\n"
               "    _moet_k31_execute_model = GPUModelRunner.execute_model\n"
               "\n"
               "    def _moet_k31_wrapped_execute_model(self, *args, **kwargs):\n"
               "        live = not kwargs.get(\"dummy_run\", False) and not kwargs.get(\"is_profile\", False)\n"
               "        if live:\n"
               "            _moet_k31.runner_before_step()\n"
               "        out = _moet_k31_execute_model(self, *args, **kwargs)\n"
               "        if live:\n"
               "            _moet_k31.runner_after_step()\n"
               "        return out\n"
               "\n"
               "    GPUModelRunner.execute_model = _moet_k31_wrapped_execute_model\n")

TARGETS = {
    "vllm/model_executor/layers/quantization/mxfp4.py": [(MX_IMPORT_OLD, MX_IMPORT_NEW), (MX_CREATE_OLD, MX_CREATE_NEW)],
    "vllm/model_executor/layers/fused_moe/b12x.py": [(B12X_IMPORT_OLD, B12X_IMPORT_NEW), (B12X_PREP_OLD, B12X_PREP_NEW),
                                                     (B12X_APPLY_OLD, B12X_APPLY_NEW), (B12X_APPLY_END_OLD, B12X_APPLY_END_NEW),
                                                     (B12X_WARM_OLD, B12X_WARM_NEW)],
}
RUNNER = "vllm/v1/worker/gpu/model_runner.py"


def patch_text(src: str, pairs: list, name: str) -> str:
    if MARK in src:
        return src
    for old, _ in pairs:
        n = src.count(old)
        if n != 1:
            raise SystemExit(f"{name}: anchor found {n} times (expected 1):\n{old}")
    for old, new in pairs:
        src = src.replace(old, new, 1)
    return src


def install(inst: Path, site: Path, arch: str, build_ext: bool) -> None:
    tier, moe = inst / "cpu_tier", inst / "cpu_moe"
    tier.mkdir(parents=True, exist_ok=True)
    moe.mkdir(parents=True, exist_ok=True)
    for f in FILES_TIER:
        shutil.copy2(HERE / f, tier / f)
    for f in FILES_MOE:
        shutil.copy2(HERE.parent / "cpu_moe" / f, moe / f)
    shutil.copy2(HERE.parent.parent / "dsv41_5090" / "engram_v2" / "uring.h", tier / "uring.h")   # the store tail's io_uring wrapper
    for tp in ("8", "4"):
        env = dict(os.environ, ARCH=arch, TP=tp, URING_DIR=str(tier), KERNEL_SRC=str(moe / "cpu_moe_k31.cpp"),
                   OUT=str(tier / f"libcpu_tier_k31_tp{tp}.so"))
        subprocess.run(["bash", str(tier / "build.sh")], check=True, env=env)
    if build_ext:
        ext_dir = tier / "torch_ext"
        ext_dir.mkdir(exist_ok=True)
        code = ("import sys; sys.path.insert(0, sys.argv[1]); from cpu_tier_gpu import cuda_ext\n"
                "for tp in (8, 4):\n"
                "    e = cuda_ext(tp); print('extension TP%d: mailbox %d B, ack %d B' % (tp, e.request_bytes(), e.ack_bytes()))\n")
        subprocess.run([sys.executable, "-c", code, str(tier)], check=True, env=dict(os.environ, K31_CPU_TIER_EXT_DIR=str(ext_dir)))
    (site / f"{MOD}.pth").write_text(str(tier) + "\n")
    print(f"runtime installed in {inst} (host libraries for {arch}{', the extension built' if build_ext else ''})")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--install-dir", default="/opt/vllm-moet/k31")
    ap.add_argument("--site", default=None, help="the directory that holds the vllm and flashinfer packages (default: where this "
                                                 "interpreter finds vllm)")
    ap.add_argument("--arch", default="znver4")
    ap.add_argument("--check", action="store_true", help="verify the anchors and the patched files' syntax; write nothing")
    ap.add_argument("--no-ext", action="store_true", help="do not build the torch extension now (it is built on first use)")
    ap.add_argument("--no-install", action="store_true", help="patch the files only (the runtime is on the path already)")
    args = ap.parse_args()
    if args.site is None:
        import importlib.util

        spec = importlib.util.find_spec("vllm")
        args.site = str(Path(spec.origin).resolve().parent.parent) if spec is not None and spec.origin else str(SITE)
    site = Path(args.site)
    for patch in ("patch_flashinfer_b12x_compact_situ.py", "patch_flashinfer_b12x_situ_dynamic.py"):
        situ = [sys.executable, str(HERE.parent / "b12x_compact_situ" / patch), "--site", str(site)]
        subprocess.run(situ + (["--check"] if args.check else []), check=True)
    patched = {}
    for rel, pairs in TARGETS.items():
        path = site / rel
        out = patch_text(path.read_text(), pairs, rel)
        compile(out, str(path), "exec")
        patched[path] = out
    runner = site / RUNNER
    rsrc = runner.read_text()
    if MARK not in rsrc:
        if "class GPUModelRunner(" not in rsrc or "    def execute_model(" not in rsrc:
            raise SystemExit(f"{runner}: no GPUModelRunner.execute_model")
        if "dummy_run: bool = False" not in rsrc or "is_profile: bool = False" not in rsrc:
            raise SystemExit(f"{runner}: execute_model has no dummy_run / is_profile keywords")
        rsrc = rsrc + RUNNER_TAIL
        compile(rsrc, str(runner), "exec")
    patched[runner] = rsrc
    if args.check:
        state = "already patched" if all(p.read_text() == out for p, out in patched.items()) else "patches apply cleanly"
        print(f"{state} (not written); runtime install skipped")
        return 0
    if not args.no_install:
        install(Path(args.install_dir), site, args.arch, not args.no_ext)
    for path, out in patched.items():
        if path.read_text() != out:
            path.write_text(out)
            print(f"patched {path}")
        else:
            print(f"{path}: already patched")
    print("enable with VLLM_MOET_K31_CPU_TIER=1")
    return 0


if __name__ == "__main__":
    sys.exit(main())
