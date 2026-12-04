#!/usr/bin/env python3
"""Idempotent patcher installing SM120 6-bpw EXL3 (L=16, K=6, mul1, H128) linear runtime into vLLM for Kimi-K3.1-Pro + DSpark.

Gated by VLLM_MOET_K31_EXL3=1 and VLLM_MOET_K31_EXL3_DIR=/exl3.
Installs & precompiles k31_exl3_linear_sm120.so (sm_120) and patches:
  1. vllm/model_executor/layers/linear.py               (UnquantizedLinearMethod.apply -> exl3_apply_layer)
  2. vllm/model_executor/model_loader/utils.py          (process_weights_after_loading -> install_exl3_weights)
  3. vllm/models/kimi_k3/nvidia/kda.py                  (guard run_kda_projection_overlap against _exl3)
  4. vllm/models/kimi_k3/nvidia/model.py                (routed_expert_down_proj exl3_scatter + KimiRoutedOutputTransform guard)
  5. vllm/models/kimi_k3/nvidia/latent_moe_runner.py    (routed_expert_up_proj exl3_addmm in _shard_up_proj_tail)
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MARK = "[vllm-moet] k31 exl3 6bpw sm120"

IMPORT_EXL3 = (
    f"# {MARK}\n"
    "try:\n"
    "    import k31_exl3_linear_sm120 as _k31_exl3\n"
    "except ImportError:\n"
    "    _k31_exl3 = None\n"
)


def patch_file(path: Path, replacements: list[tuple[str, str]], label: str) -> None:
    text = path.read_text(encoding="utf-8")
    if MARK in text:
        print(f"[skip] {label}: already patched ({path})")
        return
    new_text = text
    for old, new in replacements:
        if old not in new_text:
            raise RuntimeError(f"Anchor not found in {path} ({label}):\n{old[:240]!r}")
        new_text = new_text.replace(old, new, 1)
    path.write_text(new_text, encoding="utf-8")
    print(f"[ok  ] {label}: patched {path}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", type=Path, default=None)
    ap.add_argument("--install-dir", type=Path, default=Path("/opt/vllm-moet/k31_fast_sm120"))
    ap.add_argument("--no-build", action="store_true")
    args = ap.parse_args()

    if args.site is None:
        import vllm
        site = Path(vllm.__file__).resolve().parent.parent
    else:
        site = args.site
    vllm_root = site / "vllm"

    # 1. Install sources & precompile k31_exl3_linear_sm120.so
    args.install_dir.mkdir(parents=True, exist_ok=True)
    for fn in ("k31_exl3_linear_sm120.cu", "k31_exl3_linear_sm120.py"):
        shutil.copy2(HERE / fn, args.install_dir / fn)
    if not args.no_build:
        sys.path.insert(0, str(args.install_dir))
        os.environ["K31_FAST_SM120_EXT_DIR"] = str(args.install_dir / "ext")
        import k31_exl3_linear_sm120 as ke
        print("[build] compiling k31_exl3_linear_sm120 (sm_120)...", flush=True)
        ke.exl3_ext()
        print(f"[ok  ] precompiled k31_exl3_linear_sm120 -> {args.install_dir}/ext/k31_exl3_linear_sm120/k31_exl3_linear_sm120.so")

    # 2. linear.py: zero-alloc create_weights + guard process_weights_after_loading + dispatch _exl3 in apply
    patch_file(
        vllm_root / "model_executor/layers/linear.py",
        [
            (
                "import vllm.envs as envs\n",
                "import vllm.envs as envs\n" + IMPORT_EXL3,
            ),
            (
                "        weight_loader = extra_weight_attrs.pop(\"weight_loader\")\n"
                "        weight = ModelWeightParameter(\n",
                f"        # {MARK}: zero-alloc EXL3 6bpw weights (never allocate replaced BF16 on GPU!)\n"
                "        if _k31_exl3 is not None and _k31_exl3.try_create_exl3_weights(\n"
                "            layer, input_size_per_partition, output_partition_sizes, params_dtype, extra_weight_attrs\n"
                "        ):\n"
                "            return\n"
                "        weight_loader = extra_weight_attrs.pop(\"weight_loader\")\n"
                "        weight = ModelWeightParameter(\n",
            ),
            (
                "    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:\n",
                "    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:\n"
                f"        # {MARK}\n"
                "        if hasattr(layer, '_exl3') or hasattr(layer, '_exl3_pending'):\n"
                "            return\n",
            ),
            (
                "        # [vllm-moet] k31 fast sm120\n"
                "        if _k31_fast is not None:\n",
                f"        # {MARK}\n"
                "        if _k31_exl3 is not None and hasattr(layer, '_exl3'):\n"
                "            return _k31_exl3.exl3_apply_layer(layer, x, bias)\n"
                "        # [vllm-moet] k31 fast sm120\n"
                "        if _k31_fast is not None:\n",
            ),
        ],
        "model_executor/layers/linear.py",
    )

    # 3. model_loader/utils.py: contiguously load 6-bpw EXL3 weights AFTER MoE/b12x prepare (zero fragmentation!)
    patch_file(
        vllm_root / "model_executor/model_loader/utils.py",
        [
            (
                "import torch\n",
                "import torch\n" + IMPORT_EXL3,
            ),
            (
                "    finalize_model_weights(model, target_device)\n",
                "    finalize_model_weights(model, target_device)\n"
                f"    # {MARK}: contiguously load 6bpw EXL3 tensors after zero-alloc create_weights + b12x!\n"
                "    if _k31_exl3 is not None and _k31_exl3.EXL3_ENABLED and target_device.type == 'cuda':\n"
                "        from vllm.distributed import get_tensor_model_parallel_rank\n"
                "        _k31_exl3.install_exl3_weights(model, int(get_tensor_model_parallel_rank()), target_device, label=type(model).__name__)\n",
            ),
        ],
        "model_executor/model_loader/utils.py",
    )

    # 4. kda.py: never bypass _exl3 via run_kda_projection_overlap
    patch_file(
        vllm_root / "models/kimi_k3/nvidia/kda.py",
        [
            (
                "            and torch.cuda.is_current_stream_capturing()\n"
                "        ):\n"
                "            from vllm.models.kimi_k3.nvidia.low_latency_gemm import (\n",
                f"            # {MARK}\n"
                "            and not hasattr(self.in_proj_qkvgfab, '_exl3')\n"
                "            and torch.cuda.is_current_stream_capturing()\n"
                "        ):\n"
                "            from vllm.models.kimi_k3.nvidia.low_latency_gemm import (\n",
            ),
        ],
        "models/kimi_k3/nvidia/kda.py",
    )

    # 5. model.py: KimiRoutedOutputTransform guard + routed_expert_down_proj exl3_scatter fast path
    patch_file(
        vllm_root / "models/kimi_k3/nvidia/model.py",
        [
            (
                "import torch\n",
                "import torch\n" + IMPORT_EXL3,
            ),
            (
                "        if residual is not None and isinstance(\n"
                "            self.up_proj.quant_method, UnquantizedLinearMethod\n"
                "        ):\n",
                f"        # {MARK}\n"
                "        if residual is not None and isinstance(\n"
                "            self.up_proj.quant_method, UnquantizedLinearMethod\n"
                "        ) and not hasattr(self.up_proj, '_exl3'):\n",
            ),
            (
                "        if getattr(self, '_shard_latent_down', False):\n"
                "            if (\n"
                "                _k31_fast is not None\n"
                "                and 1 <= num_tokens <= _k31_fast.GEMV_MAX_M\n"
                "                and hidden_states.dtype == torch.bfloat16\n"
                "                and down_proj.weight.dtype == torch.bfloat16\n"
                "            ):\n",
                "        if getattr(self, '_shard_latent_down', False):\n"
                f"            # {MARK}: EXL3 6bpw scatter + PCIe IPC all-reduce fast path\n"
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
                "                routed_hidden_states = tensor_model_parallel_all_reduce(_down_partial)\n"
                "                return routed_hidden_states, router_output, topk_ids\n"
                "            if (\n"
                "                _k31_fast is not None\n"
                "                and not hasattr(down_proj, '_exl3')\n"
                "                and 1 <= num_tokens <= _k31_fast.GEMV_MAX_M\n"
                "                and hidden_states.dtype == torch.bfloat16\n"
                "                and down_proj.weight.dtype == torch.bfloat16\n"
                "            ):\n",
            ),
        ],
        "models/kimi_k3/nvidia/model.py",
    )

    # 6. latent_moe_runner.py: routed_expert_up_proj exl3_addmm in _shard_up_proj_tail
    patch_file(
        vllm_root / "models/kimi_k3/nvidia/latent_moe_runner.py",
        [
            (
                "import torch\n",
                "import torch\n" + IMPORT_EXL3,
            ),
            (
                "        # [vllm-moet] k31 fast sm120\n"
                "        weight = transform.up_proj.weight\n",
                f"        # {MARK}: EXL3 6bpw addmm into shared_output shard\n"
                "        if _k31_exl3 is not None and hasattr(transform.up_proj, '_exl3'):\n"
                "            _orig_m = transform.up_proj._exl3['orig_m']\n"
                "            shard_start = get_tensor_model_parallel_rank() * _orig_m\n"
                "            hidden_shard = shared_output.narrow(-1, shard_start, _orig_m)\n"
                "            _k31_exl3.exl3_addmm(transform.up_proj, hidden_shard, latent)\n"
                "            return self._maybe_reduce_final_output(\n"
                "                shared_output, trunc_size, output_is_reduced=False\n"
                "            )\n"
                "        # [vllm-moet] k31 fast sm120\n"
                "        weight = transform.up_proj.weight\n",
            ),
        ],
        "models/kimi_k3/nvidia/latent_moe_runner.py",
    )

    return 0


if __name__ == "__main__":
    sys.exit(main())
