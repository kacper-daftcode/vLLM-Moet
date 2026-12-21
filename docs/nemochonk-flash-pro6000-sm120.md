# Mistral 5 Flash / NemoChonk-Flash-422B-A24B-Preview on SM120 (1×, 2× and 4× RTX PRO 6000)

Reference guide for running `mistralai/NemoChonk-Flash-422B-A24B-Preview` (`422B` parameters, `24B` active, `240.52 GiB` checkpoint) on one, two or four `sm_120` RTX PRO 6000 Blackwell cards (96 GiB GDDR7) from one image, `nemochonk-flash-r13` (`Dockerfile.sm120-nemochonk-flash-pro6000`).

The image is the BF16 stack of `nemochonk-r8` ([`nemochonk-sm120.md`](nemochonk-sm120.md)) with four additions:

- **An EXL3 `7/6-bpw` trunk** (`12.83 GiB`, `KL = 0.00322–0.00388` against the BF16 model, `top1 = 97.1–98.1%`) run by **277 `cubit`-verified SM120 direct SASS cubins**: a 1-launch `K=6` `lm_head`, Fused-Epilogue `COLS=128` + `.regcount 48` co-resident `fe2r48`, Zero-Atomic Split-K `K=7`/`K=6`, and a `WNT=4` real-Hessian `K=4` draft `lm_head` for the MTP drafter.
- **SM120 kernels tuned to share an SM between the main stream and the MoE side stream:** `moe_w4a8` V5.4, 256-bit `gate_hmma256`, 1-launch `gdp_pre_smalln_fused`, `gdp_decode_post_v5`, fused `Indexer V3 + Remap`, `sparse_mqa_fp8_v3`, `0 B`-SMEM `zplane_muon_v3`, `sampling_fast_v2`, 256-bit `rms_norm_v8`, and `p2p_ar_wide` V5 (`M<=16` fused Twoshot-Wide & `4/8 MiB` `M<=32` AllGather).
- **Five `.so` binaries rewritten after compilation by `sasskit`** (Gate 0+1+3: assembled and verified by `cubit`, then kept only where a cold-L2 AB/BA run on silicon is faster with `0` bit diffs).
- **What one or two 96 GiB cards need:** host-RAM UVA `tok_embeddings`, 4-bit L=12 `trellis-kv` for Sparse-MQA, and a TP=1/TP=2 MoET Hybrid GPU + AVX-512 VNNI CPU tier.

All 37 layers of MXFP4 routed experts (`206.39 GiB`, 512 experts/layer, `H_latent=1536`, `N=7168`) remain 100% native lossless MXFP4 in all configurations, and Pixtral vision + autoregressive MTP drafting remain enabled across all three.

## Configurations

| | 4× RTX PRO 6000 (Turbo) | 2× RTX PRO 6000 (Hybrid-Turbo) | 1× RTX PRO 6000 (MoET Hybrid) |
|---|---|---|---|
| Recipe | [`nemochonk-flash-4xpro6000`](../recipes/nemochonk-flash-4xpro6000.md) | [`nemochonk-flash-2xpro6000`](../recipes/nemochonk-flash-2xpro6000.md) | [`nemochonk-flash-1xpro6000`](../recipes/nemochonk-flash-1xpro6000.md) (runbook, not in the catalog) |
| Launcher | `docker/sm120/run-nemochonk-flash-4gpu-turbo.sh` | `docker/sm120/run-nemochonk-flash-2gpu-turbo.sh` | `docker/sm120/run-nemochonk-flash-1gpu.sh` |
| Tensor parallelism | TP=4 | TP=2 | TP=1 |
| Dense trunk | EXL3 `7/6 bpw` (+9 Muon BF16) | EXL3 `7/6 bpw` (+9 Muon BF16) | EXL3 `7/6 bpw` (+9 Muon BF16) |
| Routed experts (MXFP4) | 100% on the GPUs (`51.6 GiB/card`) | `384/512` on GPUs (`77.4 GiB/card`, `99.5%` hit) + Rank-0 CPU spillover | `180/512` on GPU (`72.5 GiB`, `90.3%` hit) + AVX-512 CPU tier |
| Token embeddings | host RAM (UVA, `0 GiB` VRAM) | host RAM (UVA, `0 GiB` VRAM) | host RAM (UVA, `0 GiB` VRAM) |
| KV cache | FP8 (`3.61M` = `3.44×` @ 1M) or `trellis-kv` | FP8 (`493K`) or 4-bit `trellis-kv` (`1.36M` UVA @ 1M) | 4-bit `trellis-kv` (`574K` VRAM / `1.22M` UVA @ 1M) or FP8 (`276K`) |
| MTP draft tokens | `k=3` | `k=3` | `k=2` |
| Host requirements | PCIe P2P, `>= 64 GiB` RAM | PCIe P2P, AVX-512 VNNI, `>= 256 GiB` RAM | AVX-512 VNNI, `>= 256 GiB` RAM |

## Build & Run

```bash
# Pre-built image, shared by the three configurations (with the sasskit-rewritten binaries)
export IMAGE=ghcr.io/kacper-daftcode/vllm-moet:nemochonk-flash-r13
docker pull "$IMAGE"

# Or build it on nemochonk-r8 + the EXL3 extension of the Qwen4 image (without the sasskit rewrites)
DOCKER_BUILDKIT=1 docker build -f Dockerfile.sm120-nemochonk-flash-pro6000 \
  --build-arg BASE_IMAGE=ghcr.io/kacper-daftcode/vllm-moet:nemochonk-r8 \
  --build-arg EXL3_IMAGE=ghcr.io/kacper-daftcode/vllm-moet:qwen4-exl3-tkv-r1 \
  -t vllm-moet-sm120:nemochonk-flash-r13 .

export MODEL_DIR=/srv/models/NemoChonk-Flash-422B-A24B-Preview
export EXL3_DIR=/srv/models/NemoChonk-Flash-422B-A24B-EXL3-Trunk-d7v6
hf download mistralai/NemoChonk-Flash-422B-A24B-Preview --local-dir "$MODEL_DIR"
hf download thepiratelab/NemoChonk-Flash-422B-A24B-EXL3-Trunk-d7v6 --local-dir "$EXL3_DIR"

# 4x PRO 6000 Turbo: 100% GPU, 3.61M FP8 KV (3.44x @ 1M), 153.4 steps/s, 324-447 tok/s C=1, 687 tok/s C=4, 770 tok/s C=8
docker/sm120/run-nemochonk-flash-4gpu-turbo.sh

# Build contiguous 206.39 GiB MXFP4 expert store once (shared by 2x and 1x Hybrid)
export STORE_DIR=/srv/nemochonk-flash-hybrid/store
python3 tools/nemochonk_sm120/flash_pro6000/build_flash_store.py \
  --model-dir "$MODEL_DIR" --store-dir "$STORE_DIR"

# 2x PRO 6000 Hybrid-Turbo: 99.5% GPU hit rate, 145-175 tok/s C=1, PROFILE=fp8|vram512k|1m
PROFILE=fp8 docker/sm120/run-nemochonk-flash-2gpu-turbo.sh

# 1x PRO 6000 Hybrid: 574K VRAM / 1.22M UVA 1M ctx on a single 96 GB card (50-86 tok/s C=1)
PROFILE=vram512k docker/sm120/run-nemochonk-flash-1gpu.sh
```

## Checkpoint Budget

`NemoChonk-Flash-422B-A24B-Preview` (`240.52 GiB`) consists of `206.39 GiB` of MXFP4 routed experts (36 main + 1 MTP layer × 512 experts, `11.156 MiB`/expert), `24.69 GiB` of BF16 dense trunk, `3.16 GiB` Pixtral vision, `2.75 GiB` `lm_head`, `2.75 GiB` `tok_embeddings`, `0.50 GiB` MTP dense weights, and `0.29 GiB` of gates/indexers/norms.

- **EXL3 `7/6-bpw` trunk sidecar (`12.83 GiB`):** Hessian-calibrated EXL3 MUL1 across 627 linears — 404 `K=7` trunk linears (`mean proxy_err = 1.015e-5`, `max = 5.93e-5`) and 223 `K=6` Vision/`lm_head`/MTP linears (`mean = 1.948e-5`, `max = 2.605e-4`). Nine standalone Muon-trained FFN outliers (`layers.{5,7,12,14,16,21,26}.shared_experts.w1`, `layers.3.ffn.ffn.w1`, `mtp_linear`, `+0.51 GiB` total) are excluded automatically (`--max-proxy-err 3e-4`) and load in lossless BF16.
- **277 `cubit` SM120 direct SASS cubins (`sass/`, `sass_splitk/`, `sass_k6_splitk/`, `sass_fused/`):** assembled with `CUBIT_VERIFY=1` + `CUBIT_VERIFY_FLOW=1` (`0` RAW/WAR/recycle-stale hazards), spanning 1-launch `K=6` `lm_head` (`ol1_k6_m8_k5632`), Fused-Epilogue `COLS=128` + `.regcount 48` co-resident `fe2r48` (`K=640..7168`), Zero-Atomic Split-K `K=7` & `K=6`, `dense_k7_v2` / `dense_k6` PDL, and `WNT=4` `K=4`/`K=3` real-Hessian MTP draft `lm_head` (`draft_lm_head_k4.safetensors`). Main-stream and `moe_side_stream` use disjoint workspaces with `carveout=-1` (avoiding SM120 SMEM partition stalls alongside `moe_w4a8` `MaxShared`).
- **Dual-stream co-resident SM120 kernel stack (Waves 1–5):** `moe_w4a8` V5.4 (zero `CCTL.IVALL`, `k_static=0`, zero SMEM aliasing, 6 `sasskit`-patched kernels), zero-SMEM 256-bit `gate_hmma256` (`5.07 µs` M=4), 1-launch 352-thread `gdp_pre_smalln_fused` (`-230 µs/step`, `-40` launches), bank-free `gdp_decode_post_v5`, fused `Indexer V3 + Remap` (0 `index_remap_2048` launches), co-resident `34/17 KB` `sparse_mqa_fp8_v3`, `0 B`-SMEM lock-free `zplane_muon_v3` for the 9 Muon BF16 outliers, 1-launch `sampling_fast_v2`, 256-bit `rms_norm_v8`, and `p2p_ar_wide` V5 (`M<=16` fused 0-phase Twoshot-Wide + `4/8 MiB` `M<=32` SM CYCLIC AllGather).
- **UVA `tok_embeddings` (`flash_uva_embed.cu`):** `[262144, 5632]` BF16 table stays in pinned host RAM (`−2.75 GiB` VRAM, CUDA-graph safe).
- **4-bit L=12 `trellis-kv` (`trellis_kv_smqa.cu`):** compresses the 13 Sparse-MQA layers (`head_dim=256`, `n_kv_heads=1`, `num_heads ∈ {32, 16, 8}`) from `528 B/tok/layer` to `264 B/tok/layer` in VRAM or NUMA-local Cold-RAM UVA (`4 B/tok` VRAM + `3,432 B/tok` host RAM).

## TP=1 and TP=2 MoET Hybrid (`VLLM_MOET_FLASH_HYBRID`)

- **Shared `MAP_SHARED` store + zero RAM duplication on TP=2:** `build_flash_store.py` writes `layer00.bin..layer36.bin` (`206.39 GiB`, 512 records of `11,698,176 B` per layer). Rank 0 maps each file read-only via `mmap(PROT_READ, MAP_SHARED)` into OS page cache (avoiding `cudaHostRegister` pinning overhead on 206 GiB) and stages H2D transfers through a 374 MiB pinned bounce buffer. On TP=2, Rank 1 reads its `N/2 = 3584` shard on demand via `pread()` into its own 374 MiB bounce buffer so total host RAM remains `~215 GiB` (fits 256 GB workstations).
- **Pre-AllReduce Rank-0 CPU injection (TP=2):** Rank 0 publishes routed misses inside `shortcut_moe` before the GDP/DSA mixer, runs the AVX-512 VNNI W4A8 CPU tier (`libflash_tier.so`, up to 128 threads, `cos = 1.000000` vs GPU W4A8) on the full `N=7168` missing experts while both GPUs run mixer + shared experts + resident `N=3584` hits, and injects the FP32 CPU sum into Rank 0's `routed_out` before `routed_epilogue`'s TP=2 P2P All-Reduce (`(GPU0_hits + CPU_misses) + GPU1_hits = exact full MoE`).
- **Lockstep TP=2 LRU promotions:** every `VLLM_MOET_FLASH_PROMOTE_EVERY` steps (default `8` on TP=2, `1` on TP=1), Rank 0 computes the admission-window LRU plan and broadcasts a compact CPU tensor over Gloo so both ranks update `slot_map` and repack their respective `n_off` halves in exact lockstep without CUDA graph recapture.
- **`moe_w4a8` TP=1 `N=7168`:** `kDecF2RowScales` raised to `256` (`19.4 KB` SMEM, 3–4 CTAs/SM) and `pf_fc2_kernel` templated (`<4, 128>` for `N <= 4096` unchanged; `<3, 256>` = `44.5 KB` SMEM for `N=7168`, preserving 2 CTAs/SM; 6/6 bit-exact decode == prefill).

## Switches

All new paths are opt-in and off by default unless `VLLM_MOET_FLASH_*` is set.

| Switch | Default | 4× Turbo | 2× Hybrid-Turbo | 1× Hybrid | Mechanism |
|---|---|---|---|---|---|
| `VLLM_MOET_FLASH_EXL3_CKPT` | unset | `/exl3` | `/exl3` | `/exl3` | EXL3 `7/6-bpw` trunk, Vision and `lm_head` pack |
| `VLLM_MOET_FLASH_SASS_K7` | `1` | `1` | `1` | `1` | 22 `cubit` SM120 direct SASS `L2::evict_first` `K=7` cubins |
| `VLLM_MOET_FLASH_CPU_EMBED` | `0` | `1` | `1` | `1` | `[262144, 5632]` `tok_embeddings` in pinned host RAM (UVA) |
| `VLLM_MOET_FLASH_TRELLIS_KV` | `0` | by profile | by profile | by profile | 4-bit L=12 `trellis-kv` for 13 Sparse-MQA layers |
| `VLLM_MOET_FLASH_TRELLIS_CPU_RAM` | `0` | `0` | by profile | by profile | NUMA-local Cold-RAM UVA slab for `trellis-kv` (1M ctx) |
| `VLLM_MOET_FLASH_HYBRID` | `0` | `0` | `1` | `1` | MoET Hybrid GPU pool + Rank-0 AVX-512 VNNI CPU tier |
| `VLLM_MOET_FLASH_STORE` | `/store` | — | `/store` | `/store` | 37-layer contiguous MXFP4 expert store (`206.39 GiB`) |
| `VLLM_MOET_FLASH_SLOTS` | `180` / `384` | — | `384` | `180` | Per-layer non-uniform allocation from `placement_flash_pro6000.json` |
| `VLLM_MOET_FLASH_PROMOTE_EVERY` | `1` / `8` | — | `8` | `1` | Steps between lockstep LRU promotion syncs |
| `VLLM_MOET_FLASH_DISPATCHER_CPU` / `_POOL_CPUS` | auto | — | NUMA-local | NUMA-local | Dispatcher and AVX-512 VNNI worker CPU pinning |

## Measured Silicon Results (`nemochonk-flash-r13`, 400 W cap, Pixtral Vision + MTP ON, `0` Xids)

Full record: [`benchmarks/nemochonk-flash-422b-pro6000-2026-12-19.md`](benchmarks/nemochonk-flash-422b-pro6000-2026-12-19.md).

| Configuration | VRAM / card | KV Pool | C=1 `math_step` | `code_fib` / `prime` | Fraser greedy / sampled | C=4 / C=8 agg | Cold PF `32K` | Quality & KL vs BF16 |
|---|---:|---|---:|---:|---:|---:|---:|---|
| **4× PRO 6000 Turbo** (`r13`, `fp8`, `k=3`) | `56.78 GiB` | **`3.61M`** (`3.44×` @ 1M) | **`446.5–449.5`** (best `487.7`; **`153.4`** st/s, **`+39.3%`** vs `r9`) | **`375.6–380.3` / `388.1–429.7`** | **`323.6–332.4`** (best `347.7`) / **`294.0–302.6`** | **`686.7 / 769.5`** (`per-req 245.8 / 145.7`) | **`8.45K–8.52K`** (`6.75K` @ 5K) | `KL=0.00322–0.00388`, `top1=97.1–98.1%` (`code 100%`), NIAH 32K (`4.02s`) + Tools (`0.34s`) PASS |
| **2× PRO 6000 Hybrid-Turbo** (`r13`, `fp8`, `SLOTS=384`, `k=3`) | `86.01 GiB` | **`493K`** (`393K` ctx) | **`173.4`** (best `237.3`; `56–76` st/s across the workloads) | **`175.2 / 144.9`** (best `183.7`) | **`146.3 / 146.8`** | **`233.8`** (C=4) | `1.37K` (@ 5K) | `KL=0.00349`, `top1=97.11%` (`code 99.36%`), Tools PASS |
| **2× PRO 6000 Hybrid-Turbo** (`r9`, `1m`, Cold-RAM UVA, `k=3`) | `86.03 GiB` | **`1.36M`** (`1.30×` @ 1M) | **`165.4`** (`59.2` st/s) | **`157.9 / 148.1`** | **`126.3 / 120.6`** | — | — | `KL=0.00360`, **268K NIAH PASS** (`4.68 GiB` UVA RAM/rank) |
| **1× PRO 6000 Hybrid** (`r13`, `vram512k`, `SLOTS=180`, `k=2`) | `88.03 GiB` | **`574K`** (`1.09×` @ 512K) | **`86.0`** (best **`88.4`**, `33.0` st/s) | **`51.2 / 50.4`** (best `54.8`) | **`54.0 / 54.6`** | — | `679` (`r9`) | `KL=0.00486`, `top1=97.73%` (`code 100%`), Tools PASS |
| **1× PRO 6000 Hybrid** (`r9`, `speed`, FP8, `SLOTS=180`, `k=2`) | `88.04 GiB` | **`276K`** (`262K` ctx) | **`79.7`** (`28.6` st/s) | **`50.7 / 50.0`** | **`50.8 / 52.8`** | — | **`1,120`** (`batch=4096`) | hit `90.31%`, `gpu_wait=6 µs` |
| **1× PRO 6000 Hybrid** (`r9`, `1m`, Cold-RAM UVA, `k=2`) | `88.08 GiB` | **`1.22M`** (`1.16×` @ 1M) | **`63.3`** (`25.5` st/s) | **`48.1 / 46.4`** | **`44.0 / 51.6`** | — | — | **32K NIAH PASS** (`4.33 GiB` UVA RAM, `gpu_wait=21 µs`) |

## Files

| Path | Content |
|---|---|
| `Dockerfile.sm120-nemochonk-flash-pro6000` | unified 1×/2×/4× PRO 6000 image layered on `nemochonk-r8` + `qwen4-exl3-tkv` |
| `tools/nemochonk_sm120/flash_pro6000/patch_flash_pro6000.py`, `patch_flash_so_sasskit.py` | 16-file `--check`-verified vLLM patcher + Gate 0+1+3 `sasskit` binary surgeon |
| `tools/nemochonk_sm120/flash_pro6000/exl3_flash_{ckpt,linear}.py`, `exl3_narrow_ext.cu`, `draft_lmhead_exl3.py` | TP=1/2/4 EXL3 loader, 0-carveout `stage_in`/`epilogue_reduce` V4 & real-Hessian draft `lm_head` |
| `tools/nemochonk_sm120/flash_pro6000/sass*/` | 277 `cubit`-verified SM120 direct SASS cubins (`sass/`, `sass_splitk/`, `sass_k6_splitk/`, `sass_fused/`) |
| `tools/nemochonk_sm120/flash_pro6000/sm120_flash_ops.py` + `gdp_*`, `small_n_splitk_*`, `sm120_indexer_*`, `nemochonk_sparse_mqa_fp8_*`, `sm120_zplane_muon_v2.cu`, `sm120_norms_v2.cu`, `sm120_sampling_fast_v2.cu`, `moe_gate_topk_fused_sm120.cu` | Waves 1–5 co-resident native SM120 CUDA extensions |
| `tools/nemochonk_sm120/p2p_ar_wide/p2p_ar_wide_sm120.{cu,py}`, `p2p_allreduce_sm120_v5.cu`, `tools/nemochonk_sm120/p2p_ar_multi.py` | V5 0-phase Twoshot-Wide (`M<=16`), Per-CTA Twoshot, and 4/8 MiB SM CYCLIC AllGather (`M<=32`) |
| `tools/nemochonk_sm120/moe_w4a8/nemochonk_moe_w4a8_sm120.{cu,py}` | V5.4 zero-`CCTL.IVALL`, `k_static=0`, zero-SMEM-aliasing W4A8 MoE (`sasskit` Gate 0+1+3 certified) |
| `tools/nemochonk_sm120/flash_pro6000/flash_hybrid_{abi.h,cuda.cu,moe.py}`, `flash_tier.cpp` | TP=1 & TP=2 MoET Hybrid GPU+CPU Zen 5 512-bit AVX-512 VNNI runtime |
| `tools/nemochonk_sm120/flash_pro6000/trellis_kv_smqa.{cu,py}`, `lloyd_kv12a.f32`, `flash_uva_embed.cu` | 4-bit L=12 `trellis-kv` V2 (`MUFU.EX2` + PDL merge) & split-4 UVA `tok_embeddings` |
| `tools/nemochonk_sm120/flash_pro6000/build_flash_{store,placement}.py`, `placement_flash_pro6000.json`, `quantize_flash_exl3.py`, `test_flash_kernels.py`, `kl_yardstick_flash.py` | 206.39 GiB store builder, placement optimizer, 4-GPU EXL3 quantizer, kernel tests & KL yardstick |
