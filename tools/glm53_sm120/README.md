# `tools/glm53_sm120/` — GLM-5.3 EXL3 (3.24 bpw) kernels, runtime hooks and SM120 probes

Components for serving GLM-5.3 (753B MoE, 78 layers + MTP3 draft) with EXL3 MUL1 routed experts
(`K=3` / `K=4` per-layer mix, 3.24 bpw) on 8× RTX PRO 6000 Blackwell (`sm_120`, TP4×PP2, 41/37,
DCP1, 1M context, NVFP4 KV cache). Line reference: [`docs/glm53-sm120.md`](../../docs/glm53-sm120.md);
silicon measurements: [`docs/benchmarks/glm53-exl3-sm120-2026-12-03.md`](../../docs/benchmarks/glm53-exl3-sm120-2026-12-03.md).

## Files

| file | role | runtime switch |
|---|---|---|
| `exl3_x4c_fast.cu` | standalone CUDA C++ shared library (`libexl3_x4c_fast.so`): streaming-store `x4c_stage_in_cs_kernel`, `x4c_act_fast_kernel`, deterministic token-major gather `x4c_out_det_gather_kernel` (sorted `MAX_K=16`, zero `atomicAdd`, optional overwrite of uninitialized output buffer) and driver-API cubin launcher | `VLLM_TQ_EXL3_X4C_FAST_SO=/path/to/libexl3_x4c_fast.so` |
| `exl3_tier.py` | EXL3 routed-expert tier adapter with toggleable `ctypes` dispatch to `libexl3_x4c_fast.so` on the `x4c` prefill route; falls back to `exllamav3_ext.exl3_decode_wave_x4c_layer` when the env variable is unset | `VLLM_TQ_EXL3_X4C_FAST_SO`, `VLLM_TQ_EXL3_X4C_CHUNK` |
| `gpu_worker_single_mmap.py` | vLLM `CPUOffloadingWorker` drop-in with `_TqSingleMmapOffloadRegion`: one 4 KiB-aligned anonymous `mmap` (`MAP_PRIVATE | MAP_ANONYMOUS`, `MADV_POPULATE_WRITE`) + one `cudaHostRegister` per worker, eliminating PyTorch's ~50 % power-of-2 pinned-memory rounding | `VLLM_TQ_OFFLOAD_SINGLE_BUF=1` (default on; `0` reverts to per-tensor `pin_memory=True`) |
| `sparse_attn_indexer_l78.py` | TP/DCP replica-pair sparse-attention prefill indexer split (`VLLM_TQ_INDEXER_TP_SPLIT=<min_ctx>`) for both `DCP=1` (8-card) and `DCP=2` (4-card, splits rows 2× across replica pairs `[0,1]` / `[2,3]` before `_merge_dcp_topk_global` + 1 TP `all_gather`), with single-layer L78 draft guard | `VLLM_TQ_INDEXER_TP_SPLIT=32768`, `VLLM_TQ_INDEXER_TP_SPLIT_DRAFT=0` |
| `test_idxsplit_dcp2.py` | 4-rank CPU (`torch.distributed` gloo) proof verifying bit-exact `DCP=2` and `DCP=1` indexer split (aligned, odd, multi-chunk, zero-shard, L78 guard, fail-closed topology) | — |
| `test_glm53_4gpu_launcher.py` | CPU unit tests for `docker/sm120/run-glm53-exl3.sh` (4-card lean profiles across 64/128/256/512/751 GiB RAM, `PROMPT_LOGPROBS_SAFE=1`, 2×4-card DP=2 isolation, 8-card preset, fail-closed validation) | — |
| `scheduler_fair_slice.py` | vLLM V1 scheduler overlay adding `TQ_FAIR slice`: time-slices pure decode steps against `VLLM_TQ_FAIR_PREFILL_CHUNK` (default 1024) prefill steps on a shared engine while keeping full solo prefill chunks (`SHARED_ONLY`) and unblocking RAM-tier KV reloads | `VLLM_TQ_FAIR_PREFILL_SHARE=0.5`, `VLLM_TQ_FAIR_PREFILL_CHUNK=1024`, `VLLM_TQ_FAIR_SHORT_TOKENS=128` |
| `probe_clockbench_exl3_sm120.py` | builds 32 SM120 `cubit` microbenchmark cubins probing EXL3 ALU op pairs (`SGXT`, `PRMT`, `IDP`, `HFMA2`, `IADD3`, `IMAD`) | `CUBIT_ROOT`, `BARRACUDA_ROOT` |
| `probe_t3_quadrant_sm120.py` | builds SM120 `cubit` microbenchmark cubins measuring `HMMA.16816.F32` × EXL3-ALU quadrant interference (`(0,4)` vs `(0,1)`) and yield-flag (`Y`) scheduling across warp mixes (`4+4`, `8+4`, `8+8`, `12+4`) | `CUBIT_ROOT` |

The companion SM120 SASS generators and verified cubins live in
[`kernels/gen/gen_exl3_wave_x4c_ws8_v3.py`](../../kernels/gen/gen_exl3_wave_x4c_ws8_v3.py),
[`kernels/cubins-sm120/exl3-ws8-v3/`](../../kernels/cubins-sm120/exl3-ws8-v3/SHA256SUMS),
[`kernels/gen/gen_exl3_m8_l2ef.py`](../../kernels/gen/gen_exl3_m8_l2ef.py) and
[`kernels/cubins-sm120/exl3-m8-l2ef/`](../../kernels/cubins-sm120/exl3-m8-l2ef/SHA256SUMS)
([manifest](../../kernels/MANIFEST.md),
[2026-12-04 4×/8× record](../../docs/benchmarks/glm53-exl3-sm120-2026-12-04.md)).

## Building `libexl3_x4c_fast.so`

Pure CUDA runtime + driver `dlopen("libcuda.so.1")` with no PyTorch header dependency:

```bash
nvcc -O3 -arch=sm_120 --shared -Xcompiler -fPIC -std=c++17 \
  tools/glm53_sm120/exl3_x4c_fast.cu -ldl -o libexl3_x4c_fast.so
```
