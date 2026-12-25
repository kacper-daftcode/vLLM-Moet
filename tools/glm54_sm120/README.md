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
| `patch_glm54_sm120.py` | anchored, idempotent 18-file `--check` / `--apply` patcher fixing all 6 SM120 traps in upstream PR #77220 (`f7cfc345b9`): native MXFP8 + hybrid NVFP4/EXL3 + Marlin MoE guard, `FLASHINFER_MLA_SPARSE_SM120` dual/single-bank MLA + `DCP > 1` guard + indexer, GLM-5.4 `IDX_SPLIT` 21/21 + SM120 radix Top-2048, Dec-16 `TQ_FAIR` SRPT/anti-starve, NUMA single-mmap CPU KV offload with SWA-128 exclusion, and config-time DFlash2 K + `WIDE_MAX_ROWS` guard | `--check`, `--apply`, `--vllm-root`, `--only` |
| `reentrant_pp2.py` | Re-entrant Loop-PP2 (`cut=42`) stage planner, 4-phase cyclic schedule, mathematical proof verifier (0 duplicated physical layers, 0 duplicated Cycle-0 KV, 0 Top-K relays, 0 DFlash2 aux relays), CPU equivalence simulator, and VRAM/KV capacity calculator comparing `DP2×TP4`, `Re-entrant PP2`, `Upstream PP2 (54,52)`, and `TP8` | `VLLM_MOET_GLM54_REENTRANT_PP2=1`, `VLLM_MOET_GLM54_PP2_CUT=42` |
| `exl3_glm54_plugin.py` | `@register_quantization_config("exl3")` hybrid MXFP8 (dense/MLA/shared) + EXL3 (routed MoE) loader with idempotent `Exl3LoopTier` sharing one `Exl3LayerStore` in 128 MiB `Exl3Arena` slabs across Cycle-0 (`26..53`) and Cycle-1 (`54..81`), pure-integer `K in {3, 4, 5, 6}` fail-closed guard, silicon-proven Dual L2 Policy (`evict_first` on all routed MoE; `compact_weight_l2_policy` `"retain"` only for Cycle-0 `<= 128 MiB`), and `WIDE_MAX_ROWS` validator | `VLLM_TQ_EXL3_MOE`, `VLLM_TQ_EXL3_SLAB_MB=128`, `VLLM_MOET_EXL3_WIDE_MAX_ROWS=256` |
| `quantize_glm54_exl3.py` | loop-aware pure-integer EXL3 recipe generator (`3.08`, `3.37`, `4.50` bpw) giving 2× sensitivity weight to the 28 looped layers `L26..53` and 1.5× to tail coda `L72..77`, plus dual-cycle Hessian affinity capture schedule over both Cycle 0 and Cycle 1 | `--profile`, `--target-bpw`, `--out-map`, `--print-hessian-plan` |
| `test_glm54_sm120.py` | CPU `pytest` suite validating all patcher anchors, damp-gate FP32-eps (`1.1920929e-7`) reference math across slots `0..105`, overlapping dual-bank softmax equivalence, `IDX_SPLIT` 21/21 trunk coverage + MTP exclusion, Re-entrant PP2 proofs, `Exl3Arena` loop sharing + fractional-K rejection + recipes, and launcher `DRY=1` + fail-closed guards | `pytest` |

## Companion SM120 kernel sources (`tools/glm54_sm120/kernels/`)

Built automatically by [`Dockerfile.sm120-glm54`](../../Dockerfile.sm120-glm54)
with `-arch=sm_120a -Xfatbin=--compress-mode=none`:

- `tools/glm54_sm120/kernels/glm54_dualbank_mla_sm120.cu` — single-launch fused dual-bank sparse MLA (`VLLM_MOET_GLM54_DUALBANK_FUSED=1`)
- `tools/glm54_sm120/kernels/glm54_loop_boundary_sm120.cu` — fused damp-gate RMSNorm + cycle commit (`VLLM_MOET_GLM54_FUSED_BOUNDARY=1`) and CUDA-Graph-native device-epoch PCIe IPC `AllReduceNorm` (`glm54_launch_pcie_ipc_allreduce_norm_graph_sm120`)
- `tools/glm54_sm120/kernels/glm54_dsa_indexer_topk_sm120.cu` — SM120 DSA indexer Top-K accelerator
- `tools/glm54_sm120/kernels/gen_glm54_exl3_sass.py` — SM120 EXL3 SASS cubin generator (`K=5` / `l2ef` streaming & compact `<= 128 MiB` `l2norm` variants)

## Running the CPU test suite

```bash
uv run --with torch --with numpy --with pytest \
  pytest -v tools/glm54_sm120/test_glm54_sm120.py
```
