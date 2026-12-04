#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Opt-in, idempotent patcher for Fused PCIe IPC AllReduce + Residual + RMSNorm / AttnRes
on SM120 TP8 Kimi-K3.1-Pro + DSpark (`r12`).

Gated strictly by environment variable `VLLM_MOET_K31_FUSED_AR_RMSNORM=1` (default `0` ->
100% zero behavior change!). Granular sub-gates (default `1` when master gate is `1`):
  - `VLLM_MOET_K31_FUSED_AR_LATENT=1`   : 92x/step latent_moe_runner (H=3584, AR + RMSNorm)
  - `VLLM_MOET_K31_FUSED_AR_DSPARK=1`   : 10x/draft (up to 60x/step) DSpark (H=7168, AR + Res + RMSNorm)
  - `VLLM_MOET_K31_FUSED_AR_ATTN_RES=1` : 93x post-attn + 88x non-aux post-MoE + 1x final = 182x/step
                                          KimiDecoderLayer (H=7168, AR + AttnRes)

Patches (all idempotent with `.bak` backups on first apply):
  1. `flashinfer/data/include/flashinfer/comm/pcie_ipc_ar_fusion_sm120.cuh` (installed header)
  2. `flashinfer/data/csrc/pcie_ipc_all_reduce.cu` (TVM-FFI exports for fused RMSNorm & AttnRes)
  3. `flashinfer/comm/pcie_ipc_ar.py` (`PcieIpcAllReduceWorkspace.all_reduce_rmsnorm` / `all_reduce_attn_res`)
  4. `vllm/distributed/device_communicators/flashinfer_pcie_ipc_all_reduce.py`
     (`FlashInferPcieIpcAllReduce.should_use_fused`, `all_reduce_rmsnorm`, `all_reduce_attn_res`)
  5. `vllm/models/kimi_k3/nvidia/latent_moe_runner.py` (`allreduce_norm_latent_out` + deferred post-MoE hook)
  6. `vllm/models/common/ops/fused_allreduce_rms_norm.py` (DSpark `fused_allreduce_rms_norm` hook)
  7. `vllm/models/kimi_k3/nvidia/model.py` (`KimiDecoderLayer` & `KimiLinearModel` post-attn/post-MoE AR+AttnRes)
"""
from __future__ import annotations

import argparse
import os
import py_compile
import shutil
import sys
from pathlib import Path

MARK = "[vllm-moet] k31 r12 fused pcie_ipc ar+rmsnorm/attn_res"
HERE = Path(__file__).resolve().parent
HEADER_SRC = HERE / "pcie_ipc_ar_fusion_sm120.cuh"


def _backup_once(path: Path) -> None:
    bak = path.with_name(path.name + ".pre_ar_fusion.bak")
    if path.exists() and not bak.exists():
        shutil.copy2(path, bak)


def _patch_text(
    path: Path,
    replacements: list[tuple[str, str]],
    *,
    dry_run: bool,
    check_only: bool,
    compile_py: bool = False,
) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"Target file not found: {path}")
    text = path.read_text(encoding="utf-8")
    if MARK in text:
        return f"OK (already patched): {path}"
    new_text = text
    for idx, (old, new) in enumerate(replacements):
        count = new_text.count(old)
        if count != 1:
            raise RuntimeError(
                f"{path}: replacement #{idx} anchor matched {count} times (expected 1)"
            )
        new_text = new_text.replace(old, new, 1)
    assert MARK in new_text
    if check_only:
        return f"NEEDS_PATCH: {path}"
    if dry_run:
        return f"DRY_RUN would patch: {path}"
    _backup_once(path)
    tmp = path.with_name(path.name + ".tmp_ar_fusion")
    tmp.write_text(new_text, encoding="utf-8")
    if compile_py:
        py_compile.compile(str(tmp), doraise=True)
    tmp.replace(path)
    return f"PATCHED: {path}"


# ---- 1. FlashInfer CSRC: pcie_ipc_all_reduce.cu --------------------------------

CU_ANCHOR_INC = '#include "flashinfer/comm/pcie_ipc_ce_ring.cuh"\n'
CU_NEW_INC = (
    '#include "flashinfer/comm/pcie_ipc_ce_ring.cuh"\n'
    f'// {MARK}\n'
    '#include "flashinfer/comm/pcie_ipc_ar_fusion_sm120.cuh"\n'
)

CU_ANCHOR_EXPORT = "TVM_FFI_DLL_EXPORT_TYPED_FUNC(pcie_ipc_all_reduce, pcie_ipc_all_reduce);\n"
CU_NEW_EXPORT = f"""TVM_FFI_DLL_EXPORT_TYPED_FUNC(pcie_ipc_all_reduce, pcie_ipc_all_reduce);

// {MARK}
void pcie_ipc_all_reduce_rmsnorm(fptr_t handle, TensorView inp, tvm::ffi::Optional<TensorView> residual,
                                 tvm::ffi::Optional<TensorView> ar_out, TensorView gamma,
                                 TensorView norm_out, double eps) {{
  auto* h = reinterpret_cast<PcieIpcHandle*>(handle);
  ffi::CUDADeviceGuard device_guard(inp.device().device_id);
  auto stream = get_stream(inp.device());
  if (h->ce.binary_flags[h->rank] != nullptr) h->launched = true;

  TVM_FFI_ICHECK_EQ(h->world_size, 8) << "fused pcie_ipc_all_reduce_rmsnorm requires TP8";
  TVM_FFI_ICHECK_EQ(encode_dlpack_dtype(inp.dtype()), bfloat16_code)
      << "fused pcie_ipc_all_reduce_rmsnorm requires bfloat16";
  TVM_FFI_ICHECK(inp.IsContiguous() && gamma.IsContiguous() && norm_out.IsContiguous())
      << "inp, gamma, norm_out must be contiguous";
  TVM_FFI_ICHECK_EQ(inp.ndim(), 2) << "inp must be 2D [M, H]";
  const int num_tokens = static_cast<int>(inp.size(0));
  const int hidden_size = static_cast<int>(inp.size(1));
  TVM_FFI_ICHECK(hidden_size == 3584 || hidden_size == 7168)
      << "fused pcie_ipc_all_reduce_rmsnorm supports H in {{3584, 7168}}, got " << hidden_size;
  TVM_FFI_ICHECK_EQ(norm_out.numel(), inp.numel());
  TVM_FFI_ICHECK_EQ(gamma.numel(), hidden_size);

  nv_bfloat16* res_ptr = nullptr;
  if (residual.has_value()) {{
    const TensorView& r = residual.value();
    TVM_FFI_ICHECK(r.IsContiguous() && r.numel() == inp.numel());
    res_ptr = static_cast<nv_bfloat16*>(r.data_ptr());
  }}
  nv_bfloat16* ar_out_ptr = nullptr;
  if (ar_out.has_value()) {{
    const TensorView& ao = ar_out.value();
    TVM_FFI_ICHECK(ao.IsContiguous() && ao.numel() == inp.numel());
    ar_out_ptr = static_cast<nv_bfloat16*>(ao.data_ptr());
  }}

  cudaError_t err = fi::all_reduce_rmsnorm_bf16(
      static_cast<const nv_bfloat16*>(inp.data_ptr()),
      res_ptr,
      ar_out_ptr,
      static_cast<const nv_bfloat16*>(gamma.data_ptr()),
      static_cast<nv_bfloat16*>(norm_out.data_ptr()),
      num_tokens,
      hidden_size,
      static_cast<float>(eps),
      h->views,
      h->rank,
      h->world_size,
      h->max_blocks,
      h->max_numel,
      stream);
  if (err != cudaSuccess) {{
    TVM_FFI_LOG_AND_THROW(RuntimeError)
        << "pcie_ipc_all_reduce_rmsnorm launch failed: " << cudaGetErrorString(err);
  }}
}}

void pcie_ipc_all_reduce_attn_res(fptr_t handle, TensorView inp, TensorView prefix,
                                  TensorView blocks, TensorView norm_w, TensorView qk_w,
                                  tvm::ffi::Optional<TensorView> out_norm_w, TensorView output,
                                  int64_t num_blocks, int64_t block_write_idx,
                                  bool overwrite_prefix, double eps, double out_norm_eps) {{
  auto* h = reinterpret_cast<PcieIpcHandle*>(handle);
  ffi::CUDADeviceGuard device_guard(inp.device().device_id);
  auto stream = get_stream(inp.device());
  if (h->ce.binary_flags[h->rank] != nullptr) h->launched = true;

  TVM_FFI_ICHECK_EQ(h->world_size, 8) << "fused pcie_ipc_all_reduce_attn_res requires TP8";
  TVM_FFI_ICHECK_EQ(encode_dlpack_dtype(inp.dtype()), bfloat16_code)
      << "fused pcie_ipc_all_reduce_attn_res requires bfloat16";
  TVM_FFI_ICHECK(inp.IsContiguous() && inp.ndim() == 2 && inp.size(1) == 7168);
  const int num_tokens = static_cast<int>(inp.size(0));
  const nv_bfloat16* ow_ptr =
      out_norm_w.has_value() ? static_cast<const nv_bfloat16*>(out_norm_w.value().data_ptr())
                             : nullptr;

  cudaError_t err = fi::all_reduce_attn_res_bf16(
      static_cast<const nv_bfloat16*>(inp.data_ptr()),
      static_cast<nv_bfloat16*>(prefix.data_ptr()),
      static_cast<nv_bfloat16*>(blocks.data_ptr()),
      static_cast<const nv_bfloat16*>(norm_w.data_ptr()),
      static_cast<const nv_bfloat16*>(qk_w.data_ptr()),
      ow_ptr,
      static_cast<nv_bfloat16*>(output.data_ptr()),
      num_tokens,
      prefix.stride(0),
      blocks.stride(0),
      blocks.stride(1),
      output.stride(0),
      static_cast<int>(num_blocks),
      static_cast<int>(block_write_idx),
      overwrite_prefix,
      static_cast<float>(eps),
      static_cast<float>(out_norm_eps),
      h->views,
      h->rank,
      h->world_size,
      h->max_blocks,
      h->max_numel,
      stream);
  if (err != cudaSuccess) {{
    TVM_FFI_LOG_AND_THROW(RuntimeError)
        << "pcie_ipc_all_reduce_attn_res launch failed: " << cudaGetErrorString(err);
  }}
}}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(pcie_ipc_all_reduce_rmsnorm, pcie_ipc_all_reduce_rmsnorm);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(pcie_ipc_all_reduce_attn_res, pcie_ipc_all_reduce_attn_res);
"""

# ---- 2. FlashInfer Python: flashinfer/comm/pcie_ipc_ar.py ----------------------

FI_PY_ANCHOR_OP = """    @register_custom_op("flashinfer::pcie_ipc_all_reduce", mutates_args=["out"])
    def all_reduce(
        handle: int,
        inp: torch.Tensor,
        out: torch.Tensor,
        blocks: int,
        threads: int,
        variant: int,
        enable_pdl: bool,
    ) -> None:
        module.pcie_ipc_all_reduce(
            handle, inp, out, blocks, threads, variant, enable_pdl
        )

    return SimpleNamespace(
        workspace_size=workspace_size,
        init=init,
        dispose=dispose,
        all_reduce=all_reduce,"""

FI_PY_NEW_OP = f"""    @register_custom_op("flashinfer::pcie_ipc_all_reduce", mutates_args=["out"])
    def all_reduce(
        handle: int,
        inp: torch.Tensor,
        out: torch.Tensor,
        blocks: int,
        threads: int,
        variant: int,
        enable_pdl: bool,
    ) -> None:
        module.pcie_ipc_all_reduce(
            handle, inp, out, blocks, threads, variant, enable_pdl
        )

    # {MARK}
    @register_custom_op(
        "flashinfer::pcie_ipc_all_reduce_rmsnorm",
        mutates_args=["residual", "ar_out", "norm_out"],
    )
    def all_reduce_rmsnorm(
        handle: int,
        inp: torch.Tensor,
        residual: Optional[torch.Tensor],
        ar_out: Optional[torch.Tensor],
        gamma: torch.Tensor,
        norm_out: torch.Tensor,
        eps: float,
    ) -> None:
        module.pcie_ipc_all_reduce_rmsnorm(
            handle, inp, residual, ar_out, gamma, norm_out, eps
        )

    @register_custom_op(
        "flashinfer::pcie_ipc_all_reduce_attn_res",
        mutates_args=["prefix", "blocks", "output"],
    )
    def all_reduce_attn_res(
        handle: int,
        inp: torch.Tensor,
        prefix: torch.Tensor,
        blocks: torch.Tensor,
        norm_w: torch.Tensor,
        qk_w: torch.Tensor,
        out_norm_w: Optional[torch.Tensor],
        output: torch.Tensor,
        num_blocks: int,
        block_write_idx: int,
        overwrite_prefix: bool,
        eps: float,
        out_norm_eps: float,
    ) -> None:
        module.pcie_ipc_all_reduce_attn_res(
            handle,
            inp,
            prefix,
            blocks,
            norm_w,
            qk_w,
            out_norm_w,
            output,
            num_blocks,
            block_write_idx,
            overwrite_prefix,
            eps,
            out_norm_eps,
        )

    return SimpleNamespace(
        workspace_size=workspace_size,
        init=init,
        dispose=dispose,
        all_reduce=all_reduce,
        all_reduce_rmsnorm=all_reduce_rmsnorm,
        all_reduce_attn_res=all_reduce_attn_res,"""

FI_PY_ANCHOR_WS = """        self._launch(inp, out, config, enable_pdl)
        return out"""

FI_PY_NEW_WS = f"""        self._launch(inp, out, config, enable_pdl)
        return out

    # {MARK}
    def supports_fused_epilogue(self, inp: torch.Tensor) -> bool:
        return bool(
            self.world_size == 8
            and inp.is_cuda
            and inp.is_contiguous()
            and inp.dim() == 2
            and inp.dtype == torch.bfloat16
            and int(inp.shape[1]) in (3584, 7168)
            and 0 < int(inp.shape[0]) <= self.max_blocks
            and inp.numel() <= self.max_numel
        )

    def all_reduce_rmsnorm(
        self,
        inp: torch.Tensor,
        residual: Optional[torch.Tensor],
        gamma: torch.Tensor,
        eps: float,
        *,
        norm_out: Optional[torch.Tensor] = None,
        ar_out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        self._check_stream()
        if inp.device != self.device:
            raise ValueError(
                f"input is on {{inp.device}} but the workspace was built on {{self.device}}"
            )
        if norm_out is None:
            norm_out = torch.empty_like(inp)
        get_pcie_ipc_comm_module().all_reduce_rmsnorm(
            self.handle, inp, residual, ar_out, gamma, norm_out, float(eps)
        )
        return norm_out

    def all_reduce_attn_res(
        self,
        inp: torch.Tensor,
        prefix: torch.Tensor,
        blocks: torch.Tensor,
        norm_w: torch.Tensor,
        qk_w: torch.Tensor,
        out_norm_w: Optional[torch.Tensor],
        *,
        num_blocks: int,
        block_write_idx: int,
        overwrite_prefix: bool,
        eps: float,
        out_norm_eps: float,
        output: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        self._check_stream()
        if inp.device != self.device:
            raise ValueError(
                f"input is on {{inp.device}} but the workspace was built on {{self.device}}"
            )
        if output is None:
            output = torch.empty_like(prefix)
        get_pcie_ipc_comm_module().all_reduce_attn_res(
            self.handle,
            inp,
            prefix,
            blocks,
            norm_w,
            qk_w,
            out_norm_w,
            output,
            int(num_blocks),
            int(block_write_idx),
            bool(overwrite_prefix),
            float(eps),
            float(out_norm_eps),
        )
        return output"""

# ---- 3. vLLM Wrapper: flashinfer_pcie_ipc_all_reduce.py ------------------------

VLLM_WRAP_ANCHOR = """    def all_reduce(self, inp: torch.Tensor) -> torch.Tensor:
        assert self.workspace is not None
        return self.workspace.all_reduce(inp)"""

VLLM_WRAP_NEW = f"""    def all_reduce(self, inp: torch.Tensor) -> torch.Tensor:
        assert self.workspace is not None
        return self.workspace.all_reduce(inp)

    # {MARK}
    def should_use_fused(self, inp: torch.Tensor) -> bool:
        ws = self.workspace
        if (
            self.disabled
            or ws is None
            or self.world_size != 8
            or not self.should_use(inp)
            or not hasattr(ws, "supports_fused_epilogue")
        ):
            return False
        return bool(ws.supports_fused_epilogue(inp))

    def _call_with_rebind(self, fn):
        try:
            return fn()
        except RuntimeError as ex:
            if "already bound" not in str(ex) or torch.cuda.is_current_stream_capturing():
                raise
            torch.cuda.synchronize(self.device)
            assert self.workspace is not None
            self.workspace.rebind_stream()
            return fn()

    def all_reduce_rmsnorm(
        self,
        inp: torch.Tensor,
        residual: torch.Tensor | None,
        gamma: torch.Tensor,
        eps: float,
        *,
        norm_out: torch.Tensor | None = None,
        ar_out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        assert self.workspace is not None
        return self._call_with_rebind(
            lambda: self.workspace.all_reduce_rmsnorm(
                inp, residual, gamma, eps, norm_out=norm_out, ar_out=ar_out
            )
        )

    def all_reduce_attn_res(
        self,
        inp: torch.Tensor,
        prefix: torch.Tensor,
        blocks: torch.Tensor,
        norm_w: torch.Tensor,
        qk_w: torch.Tensor,
        out_norm_w: torch.Tensor | None,
        *,
        num_blocks: int,
        block_write_idx: int,
        overwrite_prefix: bool,
        eps: float,
        out_norm_eps: float,
        output: torch.Tensor | None = None,
    ) -> torch.Tensor:
        assert self.workspace is not None
        return self._call_with_rebind(
            lambda: self.workspace.all_reduce_attn_res(
                inp,
                prefix,
                blocks,
                norm_w,
                qk_w,
                out_norm_w,
                num_blocks=num_blocks,
                block_write_idx=block_write_idx,
                overwrite_prefix=overwrite_prefix,
                eps=eps,
                out_norm_eps=out_norm_eps,
                output=output,
            )
        )"""

# ---- 4. latent_moe_runner.py (92x width=3584 AR + RMSNorm + post-MoE defer) ----

LATENT_ANCHOR = """        if self.moe_config.tp_size == 1:
            return norm(hidden_states)"""

LATENT_NEW = f"""        if self.moe_config.tp_size == 1:
            return norm(hidden_states)

        # {MARK}: 92x/step fused PCIe IPC TP8 AllReduce + RMSNorm (H=3584, no residual)
        if (
            os.environ.get("VLLM_MOET_K31_FUSED_AR_RMSNORM", "0") == "1"
            and os.environ.get("VLLM_MOET_K31_FUSED_AR_LATENT", "1") != "0"
        ):
            _dc = get_tp_group().device_communicator
            _pcie_comm = getattr(_dc, "fi_pcie_ipc_ar_comm", None)
            if (
                _pcie_comm is not None
                and hasattr(_pcie_comm, "should_use_fused")
                and _pcie_comm.should_use_fused(hidden_states)
            ):
                return _pcie_comm.all_reduce_rmsnorm(
                    hidden_states,
                    None,
                    norm.weight,
                    norm.variance_epsilon,
                )"""

LATENT_IMPORT_ANCHOR = "import torch\n"
LATENT_IMPORT_NEW = "import os\nimport torch\n"

# ---- 5. fused_allreduce_rms_norm.py (60x/step DSpark H=7168 AR+Res+RMSNorm) ----

DSPARK_FAR_IMPORT_ANCHOR = "import torch\n"
DSPARK_FAR_IMPORT_NEW = "import os\nimport torch\n"

DSPARK_FAR_ANCHOR = """    tp_size = get_tensor_model_parallel_world_size()
    if tp_size == 1:
        if residual is None:
            return norm(hidden_states), hidden_states
        return norm(hidden_states, residual)"""

DSPARK_FAR_NEW = f"""    tp_size = get_tensor_model_parallel_world_size()
    if tp_size == 1:
        if residual is None:
            return norm(hidden_states), hidden_states
        return norm(hidden_states, residual)

    # {MARK}: 10x/draft (up to 60x/step) DSpark fused PCIe IPC TP8 AR + Residual + RMSNorm (H=7168)
    if (
        tp_size == 8
        and os.environ.get("VLLM_MOET_K31_FUSED_AR_RMSNORM", "0") == "1"
        and os.environ.get("VLLM_MOET_K31_FUSED_AR_DSPARK", "1") != "0"
    ):
        from vllm.distributed import get_tp_group

        _dc = get_tp_group().device_communicator
        _pcie_comm = getattr(_dc, "fi_pcie_ipc_ar_comm", None)
        if (
            _pcie_comm is not None
            and hasattr(_pcie_comm, "should_use_fused")
            and _pcie_comm.should_use_fused(hidden_states)
        ):
            if residual is None:
                ar_out = torch.empty_like(hidden_states)
                norm_out = _pcie_comm.all_reduce_rmsnorm(
                    hidden_states,
                    None,
                    norm.weight,
                    norm.variance_epsilon,
                    ar_out=ar_out,
                )
                return norm_out, ar_out
            norm_out = _pcie_comm.all_reduce_rmsnorm(
                hidden_states,
                residual,
                norm.weight,
                norm.variance_epsilon,
            )
            return norm_out, residual"""

# ---- 6. model.py (93x post-attn + 88x non-aux post-MoE + 1x final AR+AttnRes) --

MODEL_INIT_ANCHOR = """        if self.use_sequence_parallel:
            self.self_attn.o_proj.reduce_results = False"""

MODEL_INIT_NEW = f"""        if self.use_sequence_parallel:
            self.self_attn.o_proj.reduce_results = False

        # {MARK}: opt-in fused PCIe IPC TP8 AR + AttnRes for post-attn (93x/step) & non-aux post-MoE (88x+1x/step)
        self._k31_fuse_ar_attn_res = (
            os.environ.get("VLLM_MOET_K31_FUSED_AR_RMSNORM", "0") == "1"
            and os.environ.get("VLLM_MOET_K31_FUSED_AR_ATTN_RES", "1") != "0"
            and config.attn_res_block_size is not None
            and not self.use_sequence_parallel
            and get_tensor_model_parallel_world_size() == 8
            and getattr(self.self_attn, "gemm_rs_ar", None) is None
        )
        self._k31_defer_post_attn_ar = False
        self._k31_defer_post_mlp_ar = False
        if self._k31_fuse_ar_attn_res and hasattr(self.self_attn, "o_proj"):
            self.self_attn.o_proj.reduce_results = False
            self._k31_defer_post_attn_ar = True"""

MODEL_PRE_ATTN_ANCHOR = """        assert prefix_sum is not None
        assert residual is not None
        hidden_states = attn_res(
            prefix_sum,
            hidden_states,
            residual,
            self.self_attention_res_norm.weight,
            self.self_attention_res_proj.weight.squeeze(0),
            self.input_layernorm.weight,
            num_blocks=self.prev_valid_blocks,
            block_write_idx=(self.block_write_idx if self.is_block_write_layer else -1),
            eps=self.self_attention_res_norm.variance_epsilon,
            output_norm_eps=self.input_layernorm.variance_epsilon,
        )
        return hidden_states, prefix_sum, residual"""

MODEL_PRE_ATTN_NEW = f"""        assert prefix_sum is not None
        assert residual is not None
        _unreduced_in = bool(getattr(self, "_k31_incoming_unreduced", False))
        self._k31_incoming_unreduced = False
        if _unreduced_in and hidden_states is not None:
            _dc = get_tp_group().device_communicator
            _pcie_comm = getattr(_dc, "fi_pcie_ipc_ar_comm", None)
            if (
                _pcie_comm is not None
                and hasattr(_pcie_comm, "should_use_fused")
                and _pcie_comm.should_use_fused(hidden_states)
                and prefix_sum.stride(0) == 7168
                and 0 <= self.prev_valid_blocks <= 8
            ):
                hidden_states = _pcie_comm.all_reduce_attn_res(
                    hidden_states,
                    prefix_sum,
                    residual,
                    self.self_attention_res_norm.weight,
                    self.self_attention_res_proj.weight.squeeze(0),
                    self.input_layernorm.weight,
                    num_blocks=self.prev_valid_blocks,
                    block_write_idx=(
                        self.block_write_idx if self.is_block_write_layer else -1
                    ),
                    overwrite_prefix=False,
                    eps=self.self_attention_res_norm.variance_epsilon,
                    out_norm_eps=self.input_layernorm.variance_epsilon,
                )
                return hidden_states, prefix_sum, residual
            hidden_states = tensor_model_parallel_all_reduce(hidden_states)
        hidden_states = attn_res(
            prefix_sum,
            hidden_states,
            residual,
            self.self_attention_res_norm.weight,
            self.self_attention_res_proj.weight.squeeze(0),
            self.input_layernorm.weight,
            num_blocks=self.prev_valid_blocks,
            block_write_idx=(self.block_write_idx if self.is_block_write_layer else -1),
            eps=self.self_attention_res_norm.variance_epsilon,
            output_norm_eps=self.input_layernorm.variance_epsilon,
        )
        return hidden_states, prefix_sum, residual"""

MODEL_POST_ATTN_ANCHOR = """        assert prefix_sum is not None
        if self.is_block_write_layer:
            prefix_sum = hidden_states
            prefix_delta = None
        else:
            prefix_delta = hidden_states
        mlp_valid_blocks = self.prev_valid_blocks + self.is_block_write_layer
        hidden_states = attn_res(
            prefix_sum,
            prefix_delta,
            residual,
            self.mlp_res_norm.weight,
            self.mlp_res_proj.weight.squeeze(0),
            self.post_attention_layernorm.weight,
            num_blocks=mlp_valid_blocks,
            block_write_idx=-1,
            eps=self.mlp_res_norm.variance_epsilon,
            output_norm_eps=self.post_attention_layernorm.variance_epsilon,
        )
        return hidden_states, prefix_sum, residual"""

MODEL_POST_ATTN_NEW = f"""        assert prefix_sum is not None
        mlp_valid_blocks = self.prev_valid_blocks + self.is_block_write_layer
        if getattr(self, "_k31_defer_post_attn_ar", False):
            _dc = get_tp_group().device_communicator
            _pcie_comm = getattr(_dc, "fi_pcie_ipc_ar_comm", None)
            if (
                _pcie_comm is not None
                and hasattr(_pcie_comm, "should_use_fused")
                and _pcie_comm.should_use_fused(hidden_states)
                and prefix_sum.stride(0) == 7168
                and 0 <= mlp_valid_blocks <= 8
            ):
                hidden_states = _pcie_comm.all_reduce_attn_res(
                    hidden_states,
                    prefix_sum,
                    residual,
                    self.mlp_res_norm.weight,
                    self.mlp_res_proj.weight.squeeze(0),
                    self.post_attention_layernorm.weight,
                    num_blocks=mlp_valid_blocks,
                    block_write_idx=-1,
                    overwrite_prefix=bool(self.is_block_write_layer),
                    eps=self.mlp_res_norm.variance_epsilon,
                    out_norm_eps=self.post_attention_layernorm.variance_epsilon,
                )
                return hidden_states, prefix_sum, residual
            hidden_states = tensor_model_parallel_all_reduce(hidden_states)
        if self.is_block_write_layer:
            prefix_sum = hidden_states
            prefix_delta = None
        else:
            prefix_delta = hidden_states
        hidden_states = attn_res(
            prefix_sum,
            prefix_delta,
            residual,
            self.mlp_res_norm.weight,
            self.mlp_res_proj.weight.squeeze(0),
            self.post_attention_layernorm.weight,
            num_blocks=mlp_valid_blocks,
            block_write_idx=-1,
            eps=self.mlp_res_norm.variance_epsilon,
            output_norm_eps=self.post_attention_layernorm.variance_epsilon,
        )
        return hidden_states, prefix_sum, residual"""

MODEL_LOOP_ANCHOR = """        for layer_idx, layer in enumerate(
            self.layers[self.start_layer : self.end_layer],
            start=self.start_layer,
        ):
            hidden_states, prefix_sum, residual = layer(
                positions=positions,
                hidden_states=hidden_states,
                prefix_sum=prefix_sum,
                residual=residual,
            )"""

MODEL_LOOP_NEW = f"""        # {MARK}: configure non-aux post-MoE/MLP AR deferral once aux layers are known
        if not getattr(self, "_k31_mlp_ar_configured", False):
            self._k31_mlp_ar_configured = True
            _aux_set = set(self.aux_hidden_state_layers)
            _fuse_mlp = (
                self.use_attn_res
                and not self.use_sequence_parallel
                and get_pp_group().is_last_rank
                and get_tensor_model_parallel_world_size() == 8
                and os.environ.get("VLLM_MOET_K31_FUSED_AR_RMSNORM", "0") == "1"
                and os.environ.get("VLLM_MOET_K31_FUSED_AR_ATTN_RES", "1") != "0"
            )
            if _fuse_mlp:
                for _li, _ly in enumerate(
                    self.layers[self.start_layer : self.end_layer],
                    start=self.start_layer,
                ):
                    if (_li + 1) in _aux_set:
                        continue
                    if not _ly.is_moe_layer and hasattr(_ly.mlp, "down_proj"):
                        if getattr(_ly.mlp, "gemm_rs_ar", None) is None:
                            _ly.mlp.down_proj.reduce_results = False
                            _ly._k31_defer_post_mlp_ar = True
                    elif _ly.is_moe_layer and not getattr(_ly.mlp, "use_mega_moe", False):
                        _runner = getattr(_ly.mlp, "experts", None)
                        _mcfg = getattr(_runner, "moe_config", None)
                        _tier2_forced = (
                            os.environ.get("VLLM_MOET_K31_CPU_TIER_TAIL_TIER2", "0") == "1"
                            or bool(getattr(getattr(_ly.mlp, "routed_output_transform", None), "row_sharded", False))
                        )
                        if (
                            _tier2_forced
                            and _mcfg is not None
                            and not getattr(_runner, "_fused_output_is_reduced", False)
                        ):
                            _mcfg.skip_final_all_reduce = True
                            _ly._k31_defer_post_mlp_ar = True

        _prev_mlp_unreduced = False
        for layer_idx, layer in enumerate(
            self.layers[self.start_layer : self.end_layer],
            start=self.start_layer,
        ):
            layer._k31_incoming_unreduced = _prev_mlp_unreduced
            hidden_states, prefix_sum, residual = layer(
                positions=positions,
                hidden_states=hidden_states,
                prefix_sum=prefix_sum,
                residual=residual,
            )
            _prev_mlp_unreduced = bool(getattr(layer, "_k31_defer_post_mlp_ar", False))"""

MODEL_FINAL_ANCHOR = """        if self.use_attn_res:
            assert prefix_sum is not None
            hidden_states = attn_res(
                prefix_sum,
                hidden_states,
                residual,
                self.output_attn_res_norm.weight,
                self.output_attn_res_proj.weight.squeeze(0),
                None,
                num_blocks=self.num_attn_res_blocks,
                block_write_idx=-1,
                eps=self.output_attn_res_norm.variance_epsilon,
                output_norm_eps=0.0,
            )"""

MODEL_FINAL_NEW = f"""        if self.use_attn_res:
            assert prefix_sum is not None
            if _prev_mlp_unreduced:
                _dc = get_tp_group().device_communicator
                _pcie_comm = getattr(_dc, "fi_pcie_ipc_ar_comm", None)
                if (
                    _pcie_comm is not None
                    and hasattr(_pcie_comm, "should_use_fused")
                    and _pcie_comm.should_use_fused(hidden_states)
                    and prefix_sum.stride(0) == 7168
                    and 0 <= self.num_attn_res_blocks <= 8
                ):
                    hidden_states = _pcie_comm.all_reduce_attn_res(
                        hidden_states,
                        prefix_sum,
                        residual,
                        self.output_attn_res_norm.weight,
                        self.output_attn_res_proj.weight.squeeze(0),
                        None,
                        num_blocks=self.num_attn_res_blocks,
                        block_write_idx=-1,
                        overwrite_prefix=False,
                        eps=self.output_attn_res_norm.variance_epsilon,
                        out_norm_eps=0.0,
                    )
                    _prev_mlp_unreduced = False
                else:
                    hidden_states = tensor_model_parallel_all_reduce(hidden_states)
                    _prev_mlp_unreduced = False
                    hidden_states = attn_res(
                        prefix_sum,
                        hidden_states,
                        residual,
                        self.output_attn_res_norm.weight,
                        self.output_attn_res_proj.weight.squeeze(0),
                        None,
                        num_blocks=self.num_attn_res_blocks,
                        block_write_idx=-1,
                        eps=self.output_attn_res_norm.variance_epsilon,
                        output_norm_eps=0.0,
                    )
            else:
                hidden_states = attn_res(
                    prefix_sum,
                    hidden_states,
                    residual,
                    self.output_attn_res_norm.weight,
                    self.output_attn_res_proj.weight.squeeze(0),
                    None,
                    num_blocks=self.num_attn_res_blocks,
                    block_write_idx=-1,
                    eps=self.output_attn_res_norm.variance_epsilon,
                    output_norm_eps=0.0,
                )"""


def apply_all(
    dist_packages: Path,
    *,
    dry_run: bool = False,
    check_only: bool = False,
) -> int:
    results: list[str] = []

    # 1. Install CUDA header
    hdr_dst = dist_packages / "flashinfer/data/include/flashinfer/comm/pcie_ipc_ar_fusion_sm120.cuh"
    if not HEADER_SRC.is_file():
        raise FileNotFoundError(f"Missing CUDA header: {HEADER_SRC}")
    src_bytes = HEADER_SRC.read_bytes()
    if hdr_dst.is_file() and hdr_dst.read_bytes() == src_bytes:
        results.append(f"OK (header installed): {hdr_dst}")
    elif check_only:
        results.append(f"NEEDS_PATCH: {hdr_dst}")
    elif dry_run:
        results.append(f"DRY_RUN would install header -> {hdr_dst}")
    else:
        hdr_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(HEADER_SRC, hdr_dst)
        results.append(f"INSTALLED header: {hdr_dst}")

    # 2. Patch pcie_ipc_all_reduce.cu
    results.append(
        _patch_text(
            dist_packages / "flashinfer/data/csrc/pcie_ipc_all_reduce.cu",
            [(CU_ANCHOR_INC, CU_NEW_INC), (CU_ANCHOR_EXPORT, CU_NEW_EXPORT)],
            dry_run=dry_run,
            check_only=check_only,
            compile_py=False,
        )
    )

    # 3. Patch flashinfer/comm/pcie_ipc_ar.py
    results.append(
        _patch_text(
            dist_packages / "flashinfer/comm/pcie_ipc_ar.py",
            [(FI_PY_ANCHOR_OP, FI_PY_NEW_OP), (FI_PY_ANCHOR_WS, FI_PY_NEW_WS)],
            dry_run=dry_run,
            check_only=check_only,
            compile_py=True,
        )
    )

    # 4. Patch vllm flashinfer_pcie_ipc_all_reduce.py
    results.append(
        _patch_text(
            dist_packages / "vllm/distributed/device_communicators/flashinfer_pcie_ipc_all_reduce.py",
            [(VLLM_WRAP_ANCHOR, VLLM_WRAP_NEW)],
            dry_run=dry_run,
            check_only=check_only,
            compile_py=True,
        )
    )

    # 5. Patch latent_moe_runner.py
    latent_p = dist_packages / "vllm/models/kimi_k3/nvidia/latent_moe_runner.py"
    latent_reps = [(LATENT_ANCHOR, LATENT_NEW)]
    if "import os\n" not in latent_p.read_text(encoding="utf-8"):
        latent_reps.insert(0, (LATENT_IMPORT_ANCHOR, LATENT_IMPORT_NEW))
    results.append(
        _patch_text(latent_p, latent_reps, dry_run=dry_run, check_only=check_only, compile_py=True)
    )

    # 6. Patch fused_allreduce_rms_norm.py (DSpark)
    dspark_p = dist_packages / "vllm/models/common/ops/fused_allreduce_rms_norm.py"
    dspark_reps = [(DSPARK_FAR_ANCHOR, DSPARK_FAR_NEW)]
    if "import os\n" not in dspark_p.read_text(encoding="utf-8"):
        dspark_reps.insert(0, (DSPARK_FAR_IMPORT_ANCHOR, DSPARK_FAR_IMPORT_NEW))
    results.append(
        _patch_text(dspark_p, dspark_reps, dry_run=dry_run, check_only=check_only, compile_py=True)
    )

    # 7. Patch model.py (KimiDecoderLayer + KimiLinearModel)
    model_p = dist_packages / "vllm/models/kimi_k3/nvidia/model.py"
    model_text = model_p.read_text(encoding="utf-8")
    model_reps: list[tuple[str, str]] = []
    if "import os\n" not in model_text:
        model_reps.append(("import torch\n", "import os\nimport torch\n"))
    if "get_tp_group," not in model_text:
        model_reps.append(
            (
                "    tensor_model_parallel_all_reduce,\n",
                "    get_tp_group,\n    tensor_model_parallel_all_reduce,\n",
            )
        )
    model_reps.extend(
        [
            (MODEL_INIT_ANCHOR, MODEL_INIT_NEW),
            (MODEL_PRE_ATTN_ANCHOR, MODEL_PRE_ATTN_NEW),
            (MODEL_POST_ATTN_ANCHOR, MODEL_POST_ATTN_NEW),
            (MODEL_LOOP_ANCHOR, MODEL_LOOP_NEW),
            (MODEL_FINAL_ANCHOR, MODEL_FINAL_NEW),
        ]
    )
    results.append(
        _patch_text(model_p, model_reps, dry_run=dry_run, check_only=check_only, compile_py=True)
    )

    rc = 0
    for line in results:
        print(line)
        if line.startswith("NEEDS_PATCH"):
            rc = 1
    return rc


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--dist-packages",
        type=Path,
        default=Path("/usr/local/lib/python3.14/dist-packages"),
    )
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)
    return apply_all(args.dist_packages, dry_run=args.dry_run, check_only=args.check)


if __name__ == "__main__":
    sys.exit(main())
