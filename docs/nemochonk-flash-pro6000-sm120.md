# Mistral 5 Flash / NemoChonk-Flash-422B-A24B-Preview on SM120 (1×, 2× and 4× RTX PRO 6000 & 4× RTX 5090)

Reference guide for running `mistralai/NemoChonk-Flash-422B-A24B-Preview` (`422B` parameters, `24B` active, `240.52 GiB` checkpoint) on one, two or four `sm_120` RTX PRO 6000 Blackwell cards (96 GiB GDDR7) or **four 32 GiB RTX 5090 cards (TP=4 MoET Hybrid)** from one image, `nemochonk-flash-r14` (`Dockerfile.sm120-nemochonk-flash-pro6000`).

The image is the BF16 stack of `nemochonk-r8` ([`nemochonk-sm120.md`](nemochonk-sm120.md)) with four additions:

- **An EXL3 `7/6-bpw` trunk** (`12.83 GiB`, `KL = 0.00322–0.00388` against the BF16 model, `top1 = 97.1–98.1%`) run by **277 `cubit`-verified SM120 direct SASS cubins**: a 1-launch `K=6` `lm_head`, Fused-Epilogue `COLS=128` + `.regcount 48` co-resident `fe2r48`, Zero-Atomic Split-K `K=7`/`K=6`, and a `WNT=4` real-Hessian `K=4` draft `lm_head` for the MTP drafter.
- **SM120 kernels tuned to share an SM between the main stream and the MoE side stream:** `moe_w4a8` V5.4, 256-bit `gate_hmma256`, 1-launch `gdp_pre_smalln_fused`, `gdp_decode_post_v5`, fused `Indexer V3 + Remap`, `sparse_mqa_fp8_v3`, `0 B`-SMEM `zplane_muon_v3`, `sampling_fast_v2`, 256-bit `rms_norm_v8`, and `p2p_ar_wide` V5 (`M<=16` fused Twoshot-Wide & `4/8 MiB` `M<=32` AllGather).
- **Five `.so` binaries rewritten after compilation by `sasskit`** (Gate 0+1+3: assembled and verified by `cubit`, then kept only where a cold-L2 AB/BA run on silicon is faster with `0` bit diffs).
- **What one or two 96 GiB cards need:** host-RAM UVA `tok_embeddings`, 4-bit L=12 `trellis-kv` for Sparse-MQA, and a TP=1/TP=2 MoET Hybrid GPU + AVX-512 VNNI CPU tier.

All 37 layers of MXFP4 routed experts (`206.39 GiB`, 512 experts/layer, `H_latent=1536`, `N=7168`) remain 100% native lossless MXFP4 in all configurations, and Pixtral vision + autoregressive MTP drafting remain enabled across all three.

## Configurations

| | 4× RTX PRO 6000 (Turbo) | 4× RTX PRO 6000 (Official BF16) | 2× RTX PRO 6000 (Hybrid-Turbo) | 1× RTX PRO 6000 (MoET Hybrid) |
|---|---|---|---|---|
| Recipe | [`nemochonk-flash-4xpro6000`](../recipes/nemochonk-flash-4xpro6000.md) | [`nemochonk-flash-bf16-4xpro6000`](../recipes/nemochonk-flash-bf16-4xpro6000.md) | [`nemochonk-flash-2xpro6000`](../recipes/nemochonk-flash-2xpro6000.md) | [`nemochonk-flash-1xpro6000`](../recipes/nemochonk-flash-1xpro6000.md) |
| Launcher | `docker/sm120/run-nemochonk-flash-4gpu-turbo.sh` | `docker/sm120/run-nemochonk.sh` (`SERVED=1`) | `docker/sm120/run-nemochonk-flash-2gpu-turbo.sh` | `docker/sm120/run-nemochonk-flash-1gpu.sh` |
| Tensor parallelism | TP=4 | TP=4 | TP=2 | TP=1 |
| Dense trunk | EXL3 `7/6 bpw` (+9 Muon BF16) | 100% official BF16 (+Zero-Plane 12+4) | EXL3 `7/6 bpw` (+9 Muon BF16) | EXL3 `7/6 bpw` (+9 Muon BF16) |
| Routed experts (MXFP4) | 100% on the GPUs (`51.6 GiB/card`) | 100% on the GPUs (`51.6 GiB/card`) | `384/512` on GPUs (`77.4 GiB/card`, `99.6%` hit) + Rank-0 CPU spillover | `180/512` on GPU (`72.5 GiB`, `91.6%` hit) + AVX-512 CPU tier |
| Token embeddings | host RAM (UVA, `0 GiB` VRAM) | host RAM (UVA, `0 GiB` VRAM) | host RAM (UVA, `0 GiB` VRAM) | host RAM (UVA, `0 GiB` VRAM) |
| KV cache | FP8 (`3.61M` = `3.44×` @ 1M) or `trellis-kv` | FP8 (`1.75M` = `1.67×` @ 1M) | FP8 (`503K`) or 4-bit `trellis-kv` (`1.36M` UVA @ 1M) | 4-bit `trellis-kv` (`574K` VRAM / `1.22M` UVA @ 1M) or FP8 (`276K`) |
| MTP draft tokens | `k=3` (EXL3 `K=4` draft `lm_head`) | `k=3` (lossless `nvfp4` draft `lm_head`) | `k=3` (EXL3 `K=4` draft `lm_head`) | `k=2` (EXL3 `K=4` draft `lm_head`) |
| Host requirements | PCIe P2P, `>= 128 GiB` RAM | PCIe P2P, `>= 128 GiB` RAM | PCIe P2P, AVX-512 VNNI, `>= 256 GiB` RAM | AVX-512 VNNI, `>= 256 GiB` RAM |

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

# 4x PRO 6000 Turbo: 100% GPU, 3.61M FP8 KV (3.44x @ 1M), 153.7 steps/s, 348-488 tok/s C=1, 687 C=4, 770 C=8
docker/sm120/run-nemochonk-flash-4gpu-turbo.sh

# 4x PRO 6000 Official BF16 (no EXL3 sidecar): 1.75M FP8 KV (1.67x @ 1M), 116.2 steps/s, 242-355 C=1, 772 C=8
SERVED=1 docker/sm120/run-nemochonk.sh

# Build contiguous 206.39 GiB MXFP4 expert store once (shared by 2x and 1x Hybrid)
export STORE_DIR=/srv/nemochonk-flash-hybrid/store
python3 tools/nemochonk_sm120/flash_pro6000/build_flash_store.py \
  --model-dir "$MODEL_DIR" --store-dir "$STORE_DIR"

# 2x PRO 6000 Hybrid-Turbo: 99.6% GPU hit rate, 172-237 tok/s C=1, 315 C=4, 379 C=8, PROFILE=fp8|vram512k|1m
PROFILE=fp8 docker/sm120/run-nemochonk-flash-2gpu-turbo.sh

# 1x PRO 6000 Hybrid: 574K VRAM / 1.22M UVA 1M ctx on one 96 GB card (55-88 tok/s vram512k, 92 speed, 59 C=2)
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
| `VLLM_MOET_FLASH_HYBRID` | `0` | `0` | `1` | `1` | MoET Hybrid GPU pool + Rank-0 AVX-512 VNNI CPU tier (supports TP=1, TP=2, and TP=4 on 4× RTX 5090) |
| `VLLM_MOET_FLASH_HYBRID_OVERLAP` | `0` | `0` | `0` | `0` (`1` on 4× 5090) | Dual-Stream Hybrid Overlap: runs resident `moe_w4a8` on `moe_side_stream` concurrently with `Mixer + shared_experts` on high-priority `main_stream` and CPU misses |
| `VLLM_MOET_FLASH_MTP_SLOTS` | unset | — | — | unset (`400` on 4× 5090) | Zero-extra-VRAM slot boost for MTP `layer36` (redistributed from highest-R main layers) |
| `VLLM_MOET_FLASH_CPU_PREFILL_MAX_M` | `96` | — | `96` | `96` | Short-prompt chunked CPU-tier prefill threshold (`32 < M <= 96`; avoids PCIe scratch-streaming on short prompts) |
| `VLLM_MOET_FLASH_MADV_MODE` | `smart` (<320 GiB) / `willneed` | — | auto | auto | Evicts dead checkpoint safetensors after load and pre-faults store records (`512/512` hot in 256 GiB RAM) |
| `VLLM_MOET_FLASH_STORE` | `/store` | — | `/store` | `/store` | 37-layer contiguous MXFP4 expert store (`206.39 GiB`) |
| `VLLM_MOET_FLASH_SLOTS` | `180` / `384` | — | `384` | `180` | Per-layer non-uniform allocation from `placement_flash_pro6000.json` |
| `VLLM_MOET_FLASH_PROMOTE_EVERY` | `1` / `8` | — | `8` | `1` | Steps between lockstep LRU promotion syncs |
| `VLLM_MOET_FLASH_DISPATCHER_CPU` / `_POOL_CPUS` | auto | — | NUMA-local | NUMA-local | Dispatcher and AVX-512 VNNI worker CPU pinning |

## Measured Silicon Results (`nemochonk-flash-r13`, 400 W cap, GDDR7 `+5000`, Pixtral Vision + MTP ON, `0` Xids — best results)

Full record: [`benchmarks/nemochonk-flash-422b-pro6000-2026-12-19.md`](benchmarks/nemochonk-flash-422b-pro6000-2026-12-19.md).

| Configuration | VRAM / card | KV Pool | C=1 `math_step` | `prime` / `code_fib` | Fraser greedy / sampled | Multi-stream agg | Cold PF `47K` (`187K`) | Quality & KL vs BF16 |
|---|---:|---|---:|---:|---:|---:|---:|---|
| **4× PRO 6000 Turbo** (`r13`, `fp8`, `k=3`) | `56.78 GiB` | **`3.61M`** (`3.44×` @ 1M) | **`487.7`** (`153.7` st/s) | **`431.8 / 395.7`** | **`347.7 / 304.4`** | **`686.7`** C=4 / **`769.5`** C=8 (`885.5` GSM8K) | **`8.49K`** (`7.51K`) | GSM8K **`99/100`**, `KL=0.00295`, 3/3 NIAH (`32K/134K/269K`), Vision + Tools PASS |
| **4× PRO 6000 Official BF16** (`r13`, `SERVED=1`, `k=3`) | `68.19 GiB` | **`1.75M`** (`1.67×` @ 1M) | **`355.4`** (`116.2` st/s) | **`328.1 / 285.4`** | **`241.9 / 244.2`** | **`571.2`** C=4 / **`772.0`** C=8 (`824.5` GSM8K) | **`8.62K`** (`7.41K`) | 100% BF16 trunk, GSM8K **`99/100`**, 3/3 NIAH (`32K/134K/269K`), Vision + Tools PASS |
| **2× PRO 6000 Hybrid-Turbo** (`r13`, `fp8`, `SLOTS=384`, `k=3`) | `86.88 GiB` | **`503K`** (`393K` ctx) | **`237.3`** (pk `81.3` st/s) | **`212.9 / 205.5`** | **`172.4 / 168.8`** | **`314.5`** C=4 / **`378.9`** C=8 | **`1.95K`** (`2.11K`) | GSM8K **`99/100`**, `KL=0.00311`, `99.63%` hit (`28.4M`), 2/2 NIAH (`32K/134K`), Vision + Tools PASS |
| **2× PRO 6000 Hybrid-Turbo** (`r13`, `1m`, Cold-RAM UVA, `k=3`) | `86.91 GiB` | **`1.36M`** (`1.30×` @ 1M) | **`239.0`** (`79.0` st/s) | **`177.2 / 204.4`** | **`156.6 / 160.4`** | **`290.6`** C=4 | — | `KL=0.00331`, 2/2 NIAH (**`32K / 269K`**) PASS (`4.68 GiB` UVA RAM/rank) |
| **1× PRO 6000 Hybrid** (`r13`, `vram512k`, `SLOTS=180`, `k=2`) | `88.75 GiB` | **`574K`** (`1.09×` @ 524K) | **`88.4`** (`34.0` st/s) | **`55.4 / 60.2`** | **`57.3 / 58.7`** | **`59.1`** C=2 (`52.6` GSM8K) | **`710`** (`b=2048`) | GSM8K **`99/100`**, `KL=0.00440`, `91.6%` hit (`20.0M`), 2/2 NIAH (`32K/134K`), Vision + Tools PASS |
| **1× PRO 6000 Hybrid** (`r13`, `speed`, FP8, `SLOTS=180`, `k=2`) | `88.75 GiB` | **`276K`** (`262K` ctx) | **`92.3`** (`32.3` st/s) | **`56.3 / 54.5`** | **`61.9 / 58.0`** | **`55.1`** C=2 | **`737`** (`b=2048`) | `KL=0.00341`, `top1=97.32%` |
| **1× PRO 6000 Hybrid** (`r13`, `1m`, Cold-RAM UVA, `k=2`) | `88.76 GiB` | **`1.22M`** (`1.16×` @ 1M) | **`89.5`** (`35.2` st/s) | **`56.3 / 54.7`** | **`55.1 / 58.2`** | **`52.6`** C=2 | — | `KL=0.00401`, **32.8K NIAH PASS** (`4.33 GiB` UVA RAM) |
| **4× RTX 5090 Hybrid** (`r14`, `fp8`, `SLOTS=200`, `k=3`, `400 W / 600 W`) | `25.35 GiB` | **`271K`** (`262K` ctx) | **`180.3 / 196.3`** (`211.6` best) | **`101.3 / 95.9`** | **`108.4 / 101.0`** (`113.9 / 107.6`) | **`123.9 / 178.0`** (`195.7` OC) | **`775 / 1,017`** (`1,057` @ 187K) | GSM8K **`99/100`**, `KL=0.00383`, 3/3 NIAH (`32.8K/131K/246K`), Vision+OCR+Tools PASS |
| **4× RTX 5090 Hybrid** (`r14`, `vram512k`, `SLOTS=192`, `k=3`, `400 W / 600 W`) | `24.56 GiB` | **`586K`** (`1.12×` @ 524K) | **`148.9 / 176.8`** | **`94.1 / 94.7`** (`97.3 / 96.2`) | **`98.5 / 93.5`** (`104.0 / 91.1`) | **`113.0 / 173.1`** (`178.0` OC) | — | `KL=0.00498` (`97.73%`), **262.4K NIAH PASS** |
| **4× RTX 5090 Hybrid** (`r14`, `1m`, Cold-RAM UVA, `k=3`, `400 W / 600 W`) | `25.37 GiB` | **`1.22M`** (`1.16×` @ 1M) | **`158.1 / 172.1`** best | **`105.3 / 86.1`** | **`93.6 / 93.6`** (`98.1 / 91.9`) | — | — | `KL=0.00442` (`97.53%`), **32.8K NIAH PASS** (`4.04 GiB` UVA/rank) |
| **2× RTX 5090 Hybrid** (`r15`, `vram256k`, `SLOTS=94`, `k=2`, `400 W / 600 W`) | `26.80 GiB` | **`296K`** (`262K`, `1.13×`) | **`110.8 / 116.8`** (`120.4` best) | **`71.4 / 68.9`** (`71.2 / 74.0`) | **`70.6 / 72.7`** (`74.8 / 77.4`) | **`80.4 / 106.8`** (`83.4 / 101.7` OC) | **`953 / 928`** (`999` @ 187K) | GSM8K **`99/100`**, `KL=0.00510`, 3/3 NIAH (`32.8K/131K/246K`), Vision+OCR+Tools PASS |
| **2× RTX 5090 Hybrid** (`r15`, `fp8`, `SLOTS=90`, `k=2`, `400 W / 600 W`) | `26.00 GiB` | **`272K`** (`262K`, `1.04×`) | **`108.5 / 107.7`** (`115.1` best) | **`67.9 / 65.5`** (`66.4 / 66.5`) | **`70.8 / 69.0`** (`73.7 / 73.5`) | **`79.1 / 102.4`** (`82.4 / 97.9` OC) | **`904`** (`696` @ 7K) | `KL=0.00424` (`97.32%`), **32.8K NIAH PASS** |
| **2× RTX 5090 Hybrid** (`r15`, `vram512k`, `SLOTS=86`, `k=2`, `400 W / 600 W`) | `25.22 GiB` | **`579K`** (`1.10×` @ 524K) | **`96.4 / 105.3`** (`113.6` best) | **`64.0 / 61.4`** (`70.2 / 65.6`) | **`73.1 / 64.4`** (`71.9 / 72.1`) | **`72.3 / 96.9`** (`72.2 / 95.1` OC) | — | `KL=0.00551` (`97.94%`), **262.4K NIAH PASS** |
| **2× RTX 5090 Hybrid** (`r15`, `1m`, Cold-RAM UVA, `k=2`, `400 W / 600 W`) | `26.06 GiB` | **`1.21M`** (`1.15×` @ 1M) | **`100.3 / 100.5`** (`111.9` best) | **`61.8 / 65.0`** (`70.0 / 68.2`) | **`66.8 / 66.5`** (`70.6 / 67.3`) | **`75.7 / 75.8`** C=4 | — | `KL=0.00473` (`97.94%`, `code 100%`), **32.8K NIAH PASS** (`4.07 GiB` UVA/rank) |

Full 4× RTX 5090 record: [`benchmarks/nemochonk-flash-422b-4x5090-2026-12-21.md`](benchmarks/nemochonk-flash-422b-4x5090-2026-12-21.md); recipe: [`recipes/nemochonk-flash-4x5090.md`](../recipes/nemochonk-flash-4x5090.md).  
Full 2× RTX 5090 record: [`benchmarks/nemochonk-flash-422b-2x5090-2026-12-21.md`](benchmarks/nemochonk-flash-422b-2x5090-2026-12-21.md); recipe: [`recipes/nemochonk-flash-2x5090.md`](../recipes/nemochonk-flash-2x5090.md).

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
