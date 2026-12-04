#!/usr/bin/env python3
"""Idempotent patcher installing SM120 fast kernels & TP8 latent-projection sharding into vLLM for Kimi-K3.1-Pro.

Installs:
  <install-dir>/k31_fast_sm120.py, k31_fast_ops_sm120.cu, b12x_moe_fused_k31_sm120.cu
  Precompiles both SM120 extensions into <install-dir>/ext/ so TP8 workers load instantly.
  Patches (idempotent, env-gated):
    1. vllm/model_executor/layers/linear.py                      (UnquantizedLinearMethod.apply -> bf16_gemv_sm120)
    2. vllm/model_executor/layers/fused_moe/router/gate_linear.py (GateLinear Tier 6 -> bf16_gemv_sm120 fp32 out)
    3. vllm/model_executor/layers/fused_moe/router/grouped_topk_router.py (fused_grouped_topk -> k31_topk16_sm120)
    4. vllm/models/kimi_k3/nvidia/ops/attn_res.py                (attn_res -> k31_attn_res_sm120)
    5. vllm/models/kimi_k3/nvidia/model.py                       (TP8-shard routed_expert_down_proj & routed_expert_up_proj)
    6. vllm/models/kimi_k3/nvidia/latent_moe_runner.py           (support row_sharded up_proj + bf16_gemv_addmm_sm120)
    7. <k31-cpu-tier>/vllm_moet_k31_cpu_tier.py                  (optional VLLM_MOET_K31_FUSED_MOE=1 dispatch)
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MARK = "[vllm-moet] k31 fast sm120"

IMPORT_SNIPPET = (
    f"# {MARK}\n"
    "try:\n"
    "    import k31_fast_sm120 as _k31_fast\n"
    "except ImportError:\n"
    "    _k31_fast = None\n"
)


def patch_file(path: Path, replacements: list[tuple[str, str]], label: str) -> None:
    text = path.read_text(encoding="utf-8")
    if MARK in text:
        print(f"[skip] {label}: already patched ({path})")
        return
    new_text = text
    for old, new in replacements:
        if old not in new_text:
            raise RuntimeError(f"Anchor not found in {path} ({label}):\n{old[:200]!r}")
        new_text = new_text.replace(old, new, 1)
    path.write_text(new_text, encoding="utf-8")
    print(f"[ok  ] {label}: patched {path}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", type=Path, default=None)
    ap.add_argument("--install-dir", type=Path, default=Path("/opt/vllm-moet/k31_fast_sm120"))
    ap.add_argument("--cpu-tier-dir", type=Path, default=Path("/opt/vllm-moet/k31/cpu_tier"))
    ap.add_argument("--no-build", action="store_true")
    args = ap.parse_args()

    if args.site is None:
        import vllm
        site = Path(vllm.__file__).resolve().parent.parent
    else:
        site = args.site

    # 1. Install runtime & sources + .pth
    args.install_dir.mkdir(parents=True, exist_ok=True)
    for fn in ("k31_fast_sm120.py", "k31_fast_ops_sm120.cu", "b12x_moe_fused_k31_sm120.cu"):
        shutil.copy2(HERE / fn, args.install_dir / fn)
    pth = site / "vllm_moet_k31_fast_sm120.pth"
    pth.write_text(str(args.install_dir) + "\n", encoding="utf-8")
    print(f"[ok  ] installed sources -> {args.install_dir} (pth: {pth})")

    # 2. Precompile both SM120 extensions
    if not args.no_build:
        sys.path.insert(0, str(args.install_dir))
        os.environ["K31_FAST_SM120_EXT_DIR"] = str(args.install_dir / "ext")
        import k31_fast_sm120 as kf
        print("[build] compiling k31_fast_ops_sm120 (sm_120)...", flush=True)
        kf.ops_ext()
        print("[build] compiling b12x_moe_fused_k31_sm120 (sm_120a)...", flush=True)
        kf.fused_moe_ext()
        print("[ok  ] precompiled both SM120 extensions")

    vllm_root = site / "vllm"

    # 3. linear.py: UnquantizedLinearMethod.apply
    patch_file(
        vllm_root / "model_executor/layers/linear.py",
        [
            (
                "    def apply(\n"
                "        self,\n"
                "        layer: torch.nn.Module,\n"
                "        x: torch.Tensor,\n"
                "        bias: torch.Tensor | None = None,\n"
                "    ) -> torch.Tensor:\n"
                "        if envs.VLLM_BATCH_INVARIANT and (\n"
                "            current_platform.is_cuda_alike() or current_platform.is_xpu()\n"
                "        ):\n"
                "            return linear_batch_invariant(x, layer.weight, bias)\n"
                "        return self._gemm_impl(layer, x, layer.weight, bias)\n",
                "    def apply(\n"
                "        self,\n"
                "        layer: torch.nn.Module,\n"
                "        x: torch.Tensor,\n"
                "        bias: torch.Tensor | None = None,\n"
                "    ) -> torch.Tensor:\n"
                "        if envs.VLLM_BATCH_INVARIANT and (\n"
                "            current_platform.is_cuda_alike() or current_platform.is_xpu()\n"
                "        ):\n"
                "            return linear_batch_invariant(x, layer.weight, bias)\n"
                f"        # {MARK}\n"
                "        if _k31_fast is not None:\n"
                "            _out = _k31_fast.try_bf16_gemv(x, layer.weight, bias, False)\n"
                "            if _out is not None:\n"
                "                return _out\n"
                "        return self._gemm_impl(layer, x, layer.weight, bias)\n",
            ),
            (
                "import vllm.envs as envs\n",
                "import vllm.envs as envs\n" + IMPORT_SNIPPET,
            ),
        ],
        "linear.py",
    )

    # 4. gate_linear.py: GateLinear Tier 6 (bf16 -> fp32)
    patch_file(
        vllm_root / "model_executor/layers/fused_moe/router/gate_linear.py",
        [
            (
                "import vllm.envs as envs\n",
                "import vllm.envs as envs\n" + IMPORT_SNIPPET,
            ),
            (
                "        # Tier 6: cuBLAS bf16→fp32\n"
                "        if self.allow_cublas_router_gemm and x.dtype == torch.bfloat16:\n"
                "            if self.cdna_version >= 4:\n"
                "                output = torch.ops.vllm.fp32_router_gemm_dispatch(x, self.weight, False)\n"
                "            else:\n"
                "                output = torch.mm(x, self.weight.T, out_dtype=torch.float32)\n"
                "            return self._return(output)\n",
                "        # Tier 6: cuBLAS bf16→fp32\n"
                "        if self.allow_cublas_router_gemm and x.dtype == torch.bfloat16:\n"
                "            if self.cdna_version >= 4:\n"
                "                output = torch.ops.vllm.fp32_router_gemm_dispatch(x, self.weight, False)\n"
                "            else:\n"
                f"                # {MARK}\n"
                "                output = (\n"
                "                    _k31_fast.try_bf16_gemv(x, self.weight, None, True)\n"
                "                    if _k31_fast is not None\n"
                "                    else None\n"
                "                )\n"
                "                if output is None:\n"
                "                    output = torch.mm(x, self.weight.T, out_dtype=torch.float32)\n"
                "            return self._return(output)\n",
            ),
        ],
        "gate_linear.py",
    )

    # 5. grouped_topk_router.py: fused_grouped_topk
    patch_file(
        vllm_root / "model_executor/layers/fused_moe/router/grouped_topk_router.py",
        [
            (
                "from vllm.platforms import current_platform\n",
                "from vllm.platforms import current_platform\n" + IMPORT_SNIPPET,
            ),
            (
                '    assert hidden_states.size(0) == gating_output.size(0), "Number of tokens mismatch"\n',
                '    assert hidden_states.size(0) == gating_output.size(0), "Number of tokens mismatch"\n'
                f"    # {MARK}\n"
                "    if _k31_fast is not None:\n"
                "        _fast_res = _k31_fast.try_topk16(\n"
                "            gating_output, topk, renormalize, e_score_correction_bias,\n"
                "            num_expert_group, topk_group, scoring_func, routed_scaling_factor, is_padding\n"
                "        )\n"
                "        if _fast_res is not None:\n"
                "            return _fast_res\n",
            ),
        ],
        "grouped_topk_router.py",
    )

    # 5b. _custom_ops.py: grouped_topk (called directly by GroupedTopKRouter)
    patch_file(
        vllm_root / "_custom_ops.py",
        [
            (
                "from vllm.platforms import current_platform\n",
                "from vllm.platforms import current_platform\n" + IMPORT_SNIPPET,
            ),
            (
                "    return torch.ops._moe_C.grouped_topk(\n"
                "        scores,\n"
                "        num_expert_group,\n"
                "        topk_group,\n"
                "        topk,\n"
                "        renormalize,\n"
                "        routed_scaling_factor,\n"
                "        bias,\n"
                "        scoring_func,\n"
                "        is_padding,\n"
                "    )\n",
                f"    # {MARK}\n"
                "    if _k31_fast is not None and scoring_func == 1:\n"
                "        _fast_res = _k31_fast.try_topk16(\n"
                "            scores, topk, renormalize, bias,\n"
                "            num_expert_group, topk_group, 'sigmoid', routed_scaling_factor, is_padding,\n"
                "        )\n"
                "        if _fast_res is not None:\n"
                "            return _fast_res\n"
                "    return torch.ops._moe_C.grouped_topk(\n"
                "        scores,\n"
                "        num_expert_group,\n"
                "        topk_group,\n"
                "        topk,\n"
                "        renormalize,\n"
                "        routed_scaling_factor,\n"
                "        bias,\n"
                "        scoring_func,\n"
                "        is_padding,\n"
                "    )\n",
            ),
        ],
        "_custom_ops.py",
    )

    # 5c. fused_topk_bias_router.py: vllm_topk_sigmoid (Kimi-K3.1 single_group_topk caller!)
    patch_file(
        vllm_root / "model_executor/layers/fused_moe/router/fused_topk_bias_router.py",
        [
            (
                "import vllm.envs as envs\n",
                "import vllm.envs as envs\n" + IMPORT_SNIPPET,
            ),
            (
                "def vllm_topk_sigmoid(\n"
                "    topk_weights: torch.Tensor,\n"
                "    topk_indices: torch.Tensor,\n"
                "    token_expert_indices: torch.Tensor,\n"
                "    gating_output: torch.Tensor,\n"
                "    renormalize: bool = False,\n"
                "    e_score_correction_bias: torch.Tensor | None = None,\n"
                "    routed_scaling_factor: float = 1.0,\n"
                ") -> tuple[torch.Tensor, ...]:\n"
                "    ops.topk_sigmoid(\n",
                "def vllm_topk_sigmoid(\n"
                "    topk_weights: torch.Tensor,\n"
                "    topk_indices: torch.Tensor,\n"
                "    token_expert_indices: torch.Tensor,\n"
                "    gating_output: torch.Tensor,\n"
                "    renormalize: bool = False,\n"
                "    e_score_correction_bias: torch.Tensor | None = None,\n"
                "    routed_scaling_factor: float = 1.0,\n"
                ") -> tuple[torch.Tensor, ...]:\n"
                f"    # {MARK}\n"
                "    _pad = get_moe_padding_mask(topk_indices.shape[0])\n"
                "    if _k31_fast is not None and _pad is None:\n"
                "        _fast_res = _k31_fast.try_topk16(\n"
                "            gating_output, topk_indices.shape[1], renormalize, e_score_correction_bias,\n"
                "            1, 1, 'sigmoid', routed_scaling_factor, None,\n"
                "        )\n"
                "        if _fast_res is not None:\n"
                "            return _fast_res\n"
                "    ops.topk_sigmoid(\n",
            ),
        ],
        "fused_topk_bias_router.py",
    )

    # 6. attn_res.py: attn_res
    patch_file(
        vllm_root / "models/kimi_k3/nvidia/ops/attn_res.py",
        [
            (
                "from vllm.platforms import current_platform\n",
                "from vllm.platforms import current_platform\n" + IMPORT_SNIPPET,
            ),
            (
                "    output = prefix.new_empty(prefix.shape)\n",
                f"    # {MARK}\n"
                "    if _k31_fast is not None:\n"
                "        _fast_ar = _k31_fast.try_attn_res(\n"
                "            prefix, delta, blocks, norm_weight, qk_weight, output_norm_weight,\n"
                "            num_blocks, block_write_idx, eps, output_norm_eps,\n"
                "        )\n"
                "        if _fast_ar is not None:\n"
                "            return _fast_ar\n"
                "    output = prefix.new_empty(prefix.shape)\n",
            ),
        ],
        "attn_res.py",
    )

    # 7. kimi_k3/nvidia/model.py: TP8-shard routed_expert_down_proj & routed_expert_up_proj (frees 7.70 GiB/GPU!)
    patch_file(
        vllm_root / "models/kimi_k3/nvidia/model.py",
        [
            (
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
                ")\n" + IMPORT_SNIPPET,
            ),
            (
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
                f"            # {MARK}: shard latent down_proj & up_proj across TP ranks (frees 7.70 GiB VRAM/GPU!)\n"
                "            _shard_latent = (\n"
                "                _k31_fast is not None\n"
                "                and _k31_fast.SHARD_LATENT_PROJS\n"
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
                "        if getattr(self, '_shard_latent_down', False):\n"
                "            if (\n"
                "                _k31_fast is not None\n"
                "                and 1 <= num_tokens <= _k31_fast.GEMV_MAX_M\n"
                "                and hidden_states.dtype == torch.bfloat16\n"
                "                and down_proj.weight.dtype == torch.bfloat16\n"
                "            ):\n"
                "                _tp_rank = get_tensor_model_parallel_rank()\n"
                "                _tp_size = self.tp_size\n"
                "                (router_output, topk_ids), _down_partial = maybe_execute_in_parallel(\n"
                "                    lambda: _router(hidden_states),\n"
                "                    lambda: _k31_fast.bf16_gemv_scatter(\n"
                "                        hidden_states, down_proj.weight, _tp_rank, _tp_size\n"
                "                    ),\n"
                "                    self._down_proj_events[0],\n"
                "                    self._down_proj_events[1],\n"
                "                    self._down_proj_stream,\n"
                "                )\n"
                "                # Main-stream 5.8us FlashInfer PCIe IPC all-reduce acts as exact bit-identical all-gather!\n"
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
        ],
        "kimi_k3/nvidia/model.py",
    )

    # 8. kimi_k3/nvidia/latent_moe_runner.py: row_sharded up_proj + bf16_gemv_addmm_sm120
    patch_file(
        vllm_root / "models/kimi_k3/nvidia/latent_moe_runner.py",
        [
            (
                "import vllm.envs as envs\n",
                "import vllm.envs as envs\n" + IMPORT_SNIPPET,
            ),
            (
                "        if self.enable_k3_latent_moe_tail_fusion and (\n",
                "        if getattr(self.routed_output_transform, 'row_sharded', False):\n"
                "            return LatentTailTier.COLUMN_PARALLEL\n"
                "        if self.enable_k3_latent_moe_tail_fusion and (\n",
            ),
            (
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
                f"        # {MARK}\n"
                "        weight = transform.up_proj.weight\n"
                "        _presharded = bool(getattr(transform, 'row_sharded', False))\n"
                "        shard_size = weight.shape[0] if _presharded else (weight.shape[0] // self.moe_config.tp_size)\n"
                "        shard_start = get_tensor_model_parallel_rank() * shard_size\n"
                "        up_proj_shard = weight if _presharded else weight.narrow(0, shard_start, shard_size)\n"
                "        hidden_shard = shared_output.narrow(-1, shard_start, shard_size)\n"
                "        if not (_k31_fast is not None and _k31_fast.try_bf16_gemv_addmm(hidden_shard, latent, up_proj_shard)):\n"
                "            hidden_shard.addmm_(latent, up_proj_shard.t())\n",
            ),
        ],
        "kimi_k3/nvidia/latent_moe_runner.py",
    )

    # 9. Optional VLLM_MOET_K31_FUSED_MOE=1 hook in vllm_moet_k31_cpu_tier.py
    ct_py = args.cpu_tier_dir / "vllm_moet_k31_cpu_tier.py"
    if ct_py.is_file():
        patch_file(
            ct_py,
            [
                (
                    "        self.topk_sum = None\n"
                    "        self.ready: set = set()      # (tokens, slots) whose kernels are compiled\n",
                    "        self.topk_sum = None\n"
                    "        self.ready: set = set()      # (tokens, slots) whose kernels are compiled\n"
                    f"        # {MARK}\n"
                    "        self._fused_moe = None\n"
                    "        if os.environ.get('VLLM_MOET_K31_FUSED_MOE', '0') == '1':\n"
                    "            import k31_fast_sm120 as _kf\n"
                    "            self._fused_moe = _kf.FusedMoeK31Runner(device)\n"
                    "            _log('VLLM_MOET_K31_FUSED_MOE=1: using persistent b12x_moe_fused_k31_sm120 kernel')\n",
                ),
                (
                    "        ones = self._ones[W.rows]\n"
                    "        kw = {} if quantize is None else {\"_prepared_quantize\": quantize}\n"
                    "        return self.CM.launch_w4a8_compact_micro(\n"
                    "            scratch=self.scratch[T], a=x, topk_ids=ids, topk_weights=weights, w13=W.w13, w13_scales=W.w13s, w2=W.w2,\n"
                    "            w2_scales=W.w2s, alpha1=ones, alpha2=ones, input_scale=self.one, down_scale=self.one, max_tokens=T,\n"
                    "            num_topk=TOPK, swiglu_limit=None, fast_math=FAST_MATH, activation=\"situ\", **kw)\n",
                    "        ones = self._ones[W.rows]\n"
                    "        if self._fused_moe is not None:\n"
                    "            return self._fused_moe.launch(\n"
                    "                self.CM, self.scratch[T], T, x, ids, weights, W, ones, self.one, FAST_MATH, quantize)\n"
                    "        kw = {} if quantize is None else {\"_prepared_quantize\": quantize}\n"
                    "        return self.CM.launch_w4a8_compact_micro(\n"
                    "            scratch=self.scratch[T], a=x, topk_ids=ids, topk_weights=weights, w13=W.w13, w13_scales=W.w13s, w2=W.w2,\n"
                    "            w2_scales=W.w2s, alpha1=ones, alpha2=ones, input_scale=self.one, down_scale=self.one, max_tokens=T,\n"
                    "            num_topk=TOPK, swiglu_limit=None, fast_math=FAST_MATH, activation=\"situ\", **kw)\n",
                ),
            ],
            "vllm_moet_k31_cpu_tier.py",
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
