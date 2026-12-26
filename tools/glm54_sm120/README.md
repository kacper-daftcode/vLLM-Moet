# `tools/glm54_sm120/` — GLM-5.4 SM120 integration stack

Integration modules, anchored vLLM PR #77220 (`f7cfc345b9`) patchers, Re-entrant
Loop-PP2 planner, hybrid MXFP8/EXL3 plugin, loop-aware integer EXL3 recipe
generator, and CPU verification suite for serving **GLM-5.4** (`zai-org/GLM-5.4`,
753B physical parameters / 78 physical layers expanded to 106 effective loop slots
with VL vision tower and DFlash2 / MTP3 speculation) on 4× or 8× RTX PRO 6000
Blackwell (`sm_120`).

Line reference: [`docs/glm54-sm120.md`](../../docs/glm54-sm120.md) |
Image: [`Dockerfile.sm120-glm54`](../../Dockerfile.sm120-glm54) |
Launcher: [`docker/sm120/run-glm54-sm120.sh`](../../docker/sm120/run-glm54-sm120.sh).

## Files

| file | role | key switches |
|---|---|---|
| `patch_glm54_sm120.py` | anchored, idempotent 19-file `--check` / `--apply` patcher fixing all 6 SM120 traps in upstream PR #77220 (`f7cfc345b9`): native MXFP8 + hybrid NVFP4/EXL3 + Marlin MoE guard, `FLASHINFER_MLA_SPARSE_SM120` dual/single-bank MLA + shared device-level Split-K workspace (`1..32` wave-aligned splits) + `DCP > 1` guard + indexer, GLM-5.4 `IDX_SPLIT` 21/21 + SM120 radix Top-2048, Dec-16 `TQ_FAIR` SRPT/anti-starve, NUMA single-mmap CPU KV offload with SWA-128 exclusion, `SM120_PCIE_IPC` AllReduce dispatch, and config-time DFlash2 K + `WIDE_MAX_ROWS` guard | `--check`, `--apply`, `--vllm-root`, `--only` |
| `pcie_ipc_ar_sm120.py` | SM120 PCIe Gen5 CUDA IPC AllReduce communicator featuring **Adaptive Single-Aperture Posted-Write Hierarchical Ring (`HRing-Free/1Ap`)** and **Fused `HRing + ResidualAdd + RMSNorm`** (`1` peer for TP4, `2` peers `next` + `rank^4` for TP8, `0.25 N` cross-NUMA, local-VRAM flag polling, CUDA-Graph-native `dev_gen[cta]`, `0` `CCTL.IVALL`, bit-exact `residual_out`) | `VLLM_MOET_GLM54_PCIE_IPC_AR=1`, `VLLM_MOET_GLM54_PCIE_IPC_MODE=hring`, `VLLM_MOET_GLM54_PCIE_IPC_MAX_BYTES=3145728`, `VLLM_MOET_GLM54_HRING_FUSED_NORM=1` |
| `patch_m3_mla_dispatch.py` | direct TVM-FFI `sparse_mla_sm120_decode_dsv3_2` dispatcher bypassing FlashInfer SM120's hardcoded `T <= 64` cutoff with Graham-optimal `cpb` up to `T=288` for `fp8_ds_mla` | `VLLM_MOET_GLM54_FORCE_DECODE_MLA=1` |
| `patch_m3_fp8_draft_head.py` | online per-channel FP8 E4M3 + dynamic per-token FP8 W8A8 (`CutlassFP8ScaledMMLinearKernel`) for DFlash2 (with fused 5-layer `_context_kv_proj`) and `ParallelLMHead` (`~2.45 GiB/GPU` VRAM saved, `2.3×` faster) | `VLLM_MOET_GLM54_FP8_DRAFT_LINEARS=1`, `VLLM_MOET_GLM54_FP8_LM_HEAD=1` |
| `patch_m5_router.py` | opt-in `MoERunner` hook routing `6144 -> 256` GLM-5.4 MoE gates to our zero-spill early-PDL SM120 `libglm54_router_topk_sm120.so` (`100%` exact top-8 ID match) | `VLLM_MOET_GLM54_FUSED_ROUTER=1` |
| `patch_m5_prologue.py` | enables side-stream overlapped `_mxfp8_prologue` (`norm_rope("kv")` + `fused_q_into` + shared `QuantizedActivation(q_c)`) for `nvfp4_ds_mla` on `FlashInferMLASparseSM120Impl` | always-clean 2-line fix |
| `patch_m7_hybrid_moe.py` | zero-copy (`0 B` extra VRAM, `0 us` runtime swizzle) hybrid NVFP4 MoE dispatcher running `B12xExperts` for `T <= 512` (decode/coding) and `flashinfer_cutlass_fused_moe` for `T > 512` (prefill, `1.62×` faster at `T=4096`) on shared `[w3, w1]` + `swizzle_blockscale` tensors | `VLLM_MOET_GLM54_HYBRID_MOE_PREFILL=1`, `VLLM_MOET_GLM54_HYBRID_MOE_MIN_TOKENS=512` |
| `patch_m8_hring_fused_norm.py` | routes all 209/step `fused_allreduce_rms_norm` boundaries directly into `k_glm54_hring_allreduce_norm_bf16_sm120` (0 separate `fused_add_rms_norm` calls in all 106 layers, `11.08 us` avg @ `T=4`) and eliminates 4/step duplicate AllReduces at DFlash2 aux hidden-state taps (`88, 94, 100, 106`) | `VLLM_MOET_GLM54_HRING_FUSED_NORM=1` (default on with HRing) |
| `reentrant_pp2.py` | Re-entrant Loop-PP2 (`cut=42`) stage planner, 4-phase cyclic schedule, mathematical proof verifier (0 duplicated physical layers, 0 duplicated Cycle-0 KV, 0 Top-K relays, 0 DFlash2 aux relays), CPU equivalence simulator, and VRAM/KV capacity calculator comparing `DP2×TP4`, `Re-entrant PP2`, `Upstream PP2 (54,52)`, and `TP8` | `VLLM_MOET_GLM54_REENTRANT_PP2=1`, `VLLM_MOET_GLM54_PP2_CUT=42` |
| `reentrant_pp2_runtime.py` | V1 cyclic PP2 runtime: persistent Stage 0/1 static GPU buffers (`~192 MiB/GPU`), zero-metadata `PyNccl` fused-group 3-hop P2P transport, and 2-phase (`Phase A` / `Phase B`) FULL CUDA Graph + Breakable PIECEWISE + Eager executor | `VLLM_MOET_GLM54_REENTRANT_PP2=1`, `VLLM_MOET_GLM54_PP2_CUT=42` |
| `patch_m9_reentrant_pp2.py` | anchored, idempotent 4-file M9 patcher wiring `reentrant_pp2_runtime.py` into `GlmLoopModel` (non-contiguous re-entrant slots, `EagleModelMixin` for zero-relay DFlash2, Stage-1 shared `embed_tokens`), `GPUModelRunner`, `ModelCudaGraphManager`, and `GPUWorker` (`~2.07M–2.11M` pure-VRAM KV on 8× PRO 6000 NVFP4, 0 duplicated layers, 0 cross-NUMA AllReduces) | `--check`, `--apply`, `--vllm-root` |
| `exl3_glm54_plugin.py` | `@register_quantization_config("exl3")` hybrid MXFP8 (dense/MLA/shared) + EXL3 (routed MoE) loader with idempotent `Exl3LoopTier` sharing one `Exl3LayerStore` in 128 MiB `Exl3Arena` slabs across Cycle-0 (`26..53`) and Cycle-1 (`54..81`), pure-integer `K in {3, 4, 5, 6}` fail-closed guard, silicon-proven Dual L2 Policy (`evict_first` on all routed MoE; `compact_weight_l2_policy` `"retain"` only for Cycle-0 `<= 128 MiB`), and `WIDE_MAX_ROWS` validator | `VLLM_TQ_EXL3_MOE`, `VLLM_TQ_EXL3_SLAB_MB=128`, `VLLM_MOET_EXL3_WIDE_MAX_ROWS=256` |
| `quantize_glm54_exl3.py` | loop-aware pure-integer EXL3 recipe generator (`3.08`, `3.37`, `4.50` bpw) giving 2× sensitivity weight to the 28 looped layers `L26..53` and 1.5× to tail coda `L72..77`, plus dual-cycle Hessian affinity capture schedule over both Cycle 0 and Cycle 1 | `--profile`, `--target-bpw`, `--out-map`, `--print-hessian-plan` |
| `test_glm54_sm120.py` | CPU `pytest` suite validating all patcher anchors, damp-gate FP32-eps (`1.1920929e-7`) reference math across slots `0..105`, overlapping dual-bank softmax equivalence, `IDX_SPLIT` 21/21 trunk coverage + MTP exclusion, Re-entrant PP2 proofs, `Exl3Arena` loop sharing + fractional-K rejection + recipes, and launcher `DRY=1` + fail-closed guards | `pytest` |

## Companion SM120 kernel sources (`tools/glm54_sm120/kernels/`)

Built automatically by [`Dockerfile.sm120-glm54`](../../Dockerfile.sm120-glm54)
with `-arch=sm_120a -Xfatbin=--compress-mode=none`:

- `tools/glm54_sm120/kernels/glm54_dualbank_mla_sm120.cu` — single-launch end-to-end FP16 `HMUL2` + `HMMA.16816.F32.F16` fused dual-bank sparse MLA (`Q` register-pinned, `20.5 KiB` SMEM -> 4 CTAs/SM, `num_splits 1..32`, `8.67 us` at `C=1` 9K ctx, `0` spills; `VLLM_MOET_GLM54_DUALBANK_FUSED=1`)
- `tools/glm54_sm120/kernels/glm54_loop_boundary_sm120.cu` — fused damp-gate RMSNorm + cycle commit (`VLLM_MOET_GLM54_FUSED_BOUNDARY=1`), inbound-pull `AllReduceNorm`, Adaptive Single-Aperture Posted-Write Hierarchical Ring `HRing-Free/1Ap` (`glm54_launch_hring_allreduce_bf16_sm120`), and **Fused `HRing + ResidualAdd + RMSNorm`** (`glm54_launch_hring_allreduce_norm_bf16_sm120`, 192 threads = 6 warps, whole-token-per-CTA register-resident overlapped AG+Add+RMSNorm, `0` spills, `<= 64` regs, `0` `CCTL.IVALL`)
- `tools/glm54_sm120/kernels/glm54_dsa_indexer_topk_sm120.cu` — SM120 `ATOMS.POPC` radix Top-2048 accelerator (`7.93 us`)
- `tools/glm54_sm120/kernels/glm54_router_topk_sm120.cu` — zero-spill early-PDL Tensor-Core/GEMV fused MoE router + bitonic Top-8 (`4.82 us` overlapped, `100%` exact ID match; `VLLM_MOET_GLM54_FUSED_ROUTER=1`)
- `tools/glm54_sm120/kernels/gen_glm54_exl3_sass.py` — 28-canon SM120 EXL3 SASS cubin generator (`K in {3,4,5}`, TP4 `I=512` & TP8 `I=256`, `l2ef` streaming & compact `<= 128 MiB` `l2norm` variants)

## Running the CPU test suite

```bash
uv run --with torch --with numpy --with pytest \
  pytest -v tools/glm54_sm120/test_glm54_sm120.py
```
