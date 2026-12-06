# `tools/qwen4_sm120/` — Qwen4-35B-A3B (EXL3 MUL1 + Cubit SM120 SASS + `trellis-kv` QSA) on 1× RTX 5090 (`sm_120`)

Quantizes `Qwen/Qwen4-35B-A3B` BF16 to EXL3 (MUL1, routed experts + 6/7-bpw dense Linears + ViT +
MTP3) and serves it on a single 32 GB RTX 5090 with:
- **Cubit SM120 direct SASS `L2::evict_first` routed MoE** (`uk{5,6}_m8w_wk8_k2048_n512` +
  `dk{5,6}_m8g_k512_n2048`, `.regcount 64`, `UR6:UR7=0x12f00000` weight `LDGSTS.E.BYPASS.128`,
  BF16-native register-cached `stage_in`/`act` + 8-warp parallel deterministic BF16 `gather_out`)
- **SM120 Tensor-Core `HMMA.16816` + `L2::evict_first` fused multi-shard BF16-native EXL3 dense**
  (`K ∈ {6, 7}`, single-launch across 1..4 shards with zero BF16↔FP16 casts and zero `torch.cat`,
  single-weight-read up to `M=32`)
- **SM120 zero-reg `LDG.E.NA.128` BF16 warp-GEMV** replacing `cutlass_80_wmma` / `gemvx` on
  unquantized tiny/skinny BF16 Linears (`hyper_connection.input_mix_weight_up`, `mlp.gate`,
  `in_proj_ba`, `shared_expert_gate`)
- **4-bit L=12 `trellis-kv` QSA KV cache** (`--kv-cache-dtype trellis`, 132 B/vector = 5.16 KiB/tok
  across 10 QSA layers) with single-launch 36 KB fused-SMEM K+V Viterbi encoder (0 global scratch,
  100% bitwise parity with `trellis-kv` reference), GQA-8 sparse paged attention, and optional
  **1M+ Cold-RAM NUMA-local UVA mode** (`VLLM_QWEN4_TRELLIS_CPU_RAM=1`) using 2-stage physical-block
  deduplication + `uint4` burst-gather into L2-hot VRAM scratch (`3.93M` token pool, native
  `max_model_len=1,048,576`, and `C=8 @ 256K` concurrent on a single 32 GB RTX 5090)
- **Lossless BF16 PLE n-gram table** (38.15 GiB) pinned in host RAM via an exact NUMA-local anonymous
  `mmap` + `cudaHostRegister` (`VLLM_PLE_CPU_OFFLOAD=1`, `VLLM_QWEN4_PLE_EXACT_MMAP=1` — eliminates
  PyTorch `CachingHostAllocator`'s 64 GiB power-of-two rounding to save 25.85 GiB and enables running
  on 64 GB workstations, even at native 1M context).

## Components

| path | role | switch |
|---|---|---|
| `recipes/qwen4-35b-a3b-exl3-{4.75,5.00,5.50,5.75}-d6.yaml`, `5.75-d7.yaml` | EXL3 MUL1 per-layer recipes (`5.75-d7`: 30× K=6 + 10× K=5 routed, 7-bpw dense Linears, 6-bpw `lm_head` + ViT, 5-bpw MTP) | `-rcp` in `convert_qwen4_exl3.sh` |
| `convert_qwen4_exl3.sh` | Resumable BF16 → EXL3 conversion driver (`exllamav3` `dev`) with `-mae` affinity Hessian & `-ngf` n-gram reuse | `GPU`, `RECIPE`, `MTP_BITS`, `NGRAM_FILE` |
| `trellis_kv_qsa/trellis_kv_qsa.cu`, `__init__.py` | SM120 CUDA extension: single-launch 36 KB fused-SMEM K+V FWHT-256 + RMS + L=12 K=4 Viterbi encoder (0 global scratch, 49.2 µs/layer in VRAM or UVA) + GQA-8 sparse paged attention + 2-stage dedup (`T=1` direct / `T<=8` SMEM / `T>8` L2 hash) + `uint4` burst-gather over NUMA-local pinned Host RAM UVA | `--kv-cache-dtype trellis`, `VLLM_QWEN4_TRELLIS_CPU_RAM=1` |
| `patch_qsa_trellis_kv.py` | Anchored, idempotent vLLM patcher wiring `--kv-cache-dtype trellis`, fused dual-KV store, NUMA-local cold-RAM `bind_kv_cache`, and packed hybrid block sizing (`get_packed_hybrid_block_size`) into `qsa.py`, `model.py`, `config/cache.py`, `utils/torch_utils.py`, `v1/kv_cache_interface.py`, `qwen4_exp_qsa_warmup.py` | baked into `Dockerfile.sm120-qwen4` |
| `exl3_vllm/qwen4_exl3_sm120.cu`, `sm120_ext.py` | SM120 Blackwell CUDA/SASS runtime: Engine A (cubit SASS `L2::evict_first` WIDE MoE), Engine B (`HMMA.16816` + `L2::evict_first` fused multi-shard BF16 EXL3 dense), Engine C (zero-reg `LDG.E.NA.128` BF16 warp-GEMV) | `VLLM_MOET_QWEN4_SASS_MOE=1`, `VLLM_MOET_QWEN4_SM120_DENSE=1`, `VLLM_MOET_QWEN4_SM120_BF16=1` |
| `exl3_vllm/` (`exl3_ckpt_qwen4.py`, `exl3_qwen4_linear.py`, `exl3_qwen4_moe.py`, `exl3_quant_config.py`) | `@register_quantization_config("exl3")` plugin for vLLM wiring Engines A/B/C + `exllamav3_ext` prefill | `--quantization exl3`, `VLLM_MOET_EXL3_CKPT` |
| `patch_exl3_qwen4.py` | Anchored, idempotent vLLM patcher registering `exl3` quantization and EXL3 `ParallelLMHead` on trunk & MTP | baked into `Dockerfile.sm120-qwen4` |
| `sass/build_qwen4_cubins.py`, `sass/gen_exl3_dense_k7.py`, `sass/out/*.cubin` | Generates `CUBIT_VERIFY=1` + `CUBIT_VERIFY_FLOW=1` SM120 direct SASS `L2::evict_first` cubins (`cubit f8f91d4a`): 6 MoE canons (`uk{5,6}_m8w{_wk8}`, `dk{5,6}_m8g`) + 4 universal multi-shard `K=7` dense canons (`dense_k7_m{8,16}_k{2048,4096}`, `UR6:UR7=0x12f00000`, `.regcount 64`, 0 RAW/WAR/WAW/recycle/tensor hazards) | `VLLM_MOET_QWEN4_SASS_MOE=1`, `VLLM_MOET_QWEN4_SASS_DENSE_K7=1` |
| `make_hybrid_base.py` | Zero-copy symlink base dir omitting BF16 expert/dense shards while keeping unquantized tensors & 128 lossless BF16 PLE shards | `MODEL_DIR` |
| `kl_yardstick_qwen4.py` | BF16 vs FP8 vs EXL3 + `trellis-kv` / NVFP4 KV KL & top-1 quality gate with 95% block-bootstrap CIs | standalone CLI |

## Measured Quality Gate (`5.75-d7`, 4K held-out Python code vs BF16 teacher, 95% block-bootstrap CI)

All rows use lossless BF16 PLE matching live vLLM serving:

| configuration | KL ↓ | ΔKL vs FP8 (BF16 KV) | ΔKL vs FP8 + NVFP4 KV | top-1 ↑ | gate |
|---|---:|---:|---:|---:|---|
| Official `Qwen4-35B-A3B-FP8` + BF16 KV | `0.01190` | `0.00000` | `-0.00269` | `97.27%` | ref |
| Official `Qwen4-35B-A3B-FP8` + native QAT NVFP4 KV | `0.01459` | `+0.00269 [+0.00104, +0.00455]` | `0.00000` | `96.83%` | FAIL vs FP8+BF16 |
| `EXL3 5.75-d7` + BF16 KV | `0.01050` | **`-0.00140 [-0.00233, -0.00055]`** | `-0.00409 [-0.00629, -0.00209]` | `97.17%` | **PASS** |
| **`EXL3 5.75-d7` + `trellis-kv` (132 B/vec, served)** | **`0.01184`** | **`-0.00007 [-0.00135, +0.00108]`** | **`-0.00275 [-0.00443, -0.00122]` (−19%)** | **`96.88%`** | **PASS / BETTER** |

Pure KV A/B on BF16 weights: `trellis-kv` (132 B/vec, `KL = 0.00385`, `top-1 = 99.02%`) achieves
**2.22× lower KL** than Qwen4's own QAT-trained NVFP4 KV (144 B/vec, `KL = 0.00853`, `top-1 = 98.19%`)
while using 8.3% less KV VRAM.

## Certified Live Benchmarks on 1× RTX 5090 (`5.75-d7` + `trellis-kv` + MTP3 + ViT)

| metric | baseline (`exl3_moe_coop` + `BC_LinearEXL3` + 2-pass `trellis-kv`) | **SM120 Blackwell (Cubit SASS L2EF + `HMMA.16816` + `LDG.E.NA` + SMEM `trellis-kv`)** | speedup |
|---|---:|---:|---:|
| **C=1 decode (code, 400 tok, MTP3)** | `202.4 tok/s` | **`368.4 tok/s`** | **`1.82×` (+82%)** |
| **C=1 decode (prose, 300 tok, MTP3)** | `~185 tok/s` | **`316.7 tok/s`** | **`1.71×`** |
| **C=1 decode (thinking `low`, MTP3)** | `212.8 tok/s` | **`301.2 tok/s`** | **`1.42×`** |
| **C=2 concurrent (code, MTP3)** | — | **`534.2 tok/s`** (`267.1 / stream`) | — |
| **C=4 concurrent (code, MTP3)** | `591.5 tok/s` (`147.9 / stream`) | **`856.8 tok/s`** (`214.2 / stream`) | **`1.45×`** |
| **208K needle cold prefill (`trellis-kv`)** | `3,542 tok/s` (203.6K) | **`3,849 tok/s`** (208,094 tok in 54.1 s, exact PASS) | **`+8.7%`** |
| **Decode @ 208K cached prefix (144 tok)** | `125.2 tok/s` | **`144.9 tok/s`** | **`+15.7%`** |
| **GPU KV pool (`max_model_len=262144`)** | `296,985 tok` (`1.13×`) | **`323,532 tok` (`1.23×`)**, `31,742 / 32,607 MiB` peak | `+26.5K tok` |

### 1M+ Cold-RAM `trellis-kv` Mode (`TRELLIS_CPU_RAM=1`, PCIe Gen5 x16 NUMA-local UVA)

Moving the 11 QSA main `trellis-kv` slabs to a single NUMA-local anonymous `mmap` (`cudaHostRegisterMapped`)
while keeping the FP8 QSA indexer and GDN states in GPU VRAM (packed hybrid `block_size=17,664`, 13 KV
cache groups, `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=128`) preserves **bitwise-identical `trellis-kv`**
(`0` bit diffs, `KL = 0.01184` unchanged) and expands 1× RTX 5090 capacity by **12.1×**:

| metric (`5.75-d7` + `TRELLIS_CPU_RAM=1` + `KV_CACHE_MEMORY=3000M`) | 1× RTX 5090 (`400 W` stock) | **1× RTX 5090 (`600 W`, `+300` SM / `+6000` GDDR7)** |
|---|---:|---:|
| **KV pool (`max_model_len=1,048,576`, high-RAM `3000M`)** | **`3,930,095 tok`** (`3.75×` @ 1M), `31.4 GiB` VRAM + `88.6 GiB` Host RAM | same (`3.93M` tok, `99.5%` NUMA-local) |
| **64 GB workstation 1M profile (`KV_CACHE_MEMORY=900M`, auto on `≤96 GiB`)** | **`1,172,423 tok`** (`1.12×` @ 1M), `29.6 GiB` VRAM + **`56.65 GiB`** RAM (`352.9 tok/s` C=1) | same footprint |
| **C=1 decode (code / thinking, 512 tok, MTP3)** | `360.5 tok/s` (`345` e2e) / `354.1 tok/s` | **`391.5–393.2 tok/s`** (peak **`404.3`**) |
| **C=2 / C=4 / C=8 concurrent (code, 512 tok, MTP3)** | `570.5` / `886–900` / `1,152–1,174 tok/s` | — / **`946.6–957.9`** / **`1,307.5 tok/s`** (peak **`1,320.8`**) |
| **16K / 64K / 131K cold prefill (cached decode)** | — | **`3,334`** (`330`) / **`3,119`** (`300`) / **`2,994 tok/s`** (`294`) |
| **272K needle (`269.6K tok`) cold prefill / cached decode** | `2,650 tok/s` / `242.8 tok/s` (PASS) | **`2,881.3 tok/s`** (`93.6 s`) / **`285.8 tok/s`** (PASS) |
| **512K needle (`519.2K tok`) cold prefill / cached decode** | `2,440 tok/s` (`209.9 s`) / `120.2` e2e (PASS) | **`2,797.5 tok/s`** (`185.6 s`) / **`270.7 tok/s`** dec (PASS) |
| **1M needle (`~1,000K tok`) cold prefill / cached decode** | `2,432 tok/s` (`412.1 s`) / `164.1` e2e (PASS) | **`2,726.9 tok/s`** (`366.2 s`, `−46 s`) / **`257.6 tok/s`** dec (PASS) |
| **C=8 @ 268K concurrent (`2,145,567` aggregate tok)** | **8/8 exact needle PASS** (`2,645 tok/s` pf, 0 OOM) | — |

Full `600 W` NVML MEM/SM offset sweep, GDDR7 ECC-retry verification (`+5000` vs `+6000` → `16,801 MHz`),
and `16K → 1M` prefill telemetry (`64–67 °C`, `0` Xids):
[`docs/benchmarks/qwen4-35b-a3b-rtx5090-600w-2026-12-06.md`](../../docs/benchmarks/qwen4-35b-a3b-rtx5090-600w-2026-12-06.md).

Vision (`6-bpw` EXL3 ViT) and tool calling (`qwen4` parser): **PASS**.

## Quick Workflow

1. **Convert BF16 → EXL3 (1× RTX 5090)**:
   ```bash
   GPU=0 IN_DIR=/path/to/Qwen4-35B-A3B EXL3_DIR=/path/to/exllamav3-dev \
     RECIPE=5.75-d7 MTP_BITS=5 tools/qwen4_sm120/convert_qwen4_exl3.sh
   ```
2. **Build production image and serve on 1× RTX 5090**:
   ```bash
   python3 tools/qwen4_sm120/make_hybrid_base.py --bf16-dir /path/to/Qwen4-35B-A3B --out-dir /path/to/Qwen4-35B-A3B-hybrid-base --skip-dense
   docker build -f Dockerfile.sm120-qwen4 -t vllm-moet-sm120:qwen4-exl3-tkv .
   # Standard in-VRAM mode (323K pool, 262K max_model_len, ~43 GiB Host RAM — fits 64 GB PCs):
   GPUS=0 MODEL_DIR=/path/to/Qwen4-35B-A3B-hybrid-base EXL3_CKPT_DIR=/path/to/Qwen4-35B-A3B-exl3-5.75-d7 \
     EXL3_REPO=/path/to/exllamav3-py314 KV_CACHE_MEMORY=2500M MAX_MODEL_LEN=262144 \
     docker/sm120/run-qwen4-5090.sh
   # 1M+ Cold-RAM mode (auto-selects 900M / 56.7 GiB RAM on <=96 GiB hosts, or 3000M / 3.93M pool on servers):
   GPUS=0 MODEL_DIR=/path/to/Qwen4-35B-A3B-hybrid-base EXL3_CKPT_DIR=/path/to/Qwen4-35B-A3B-exl3-5.75-d7 \
     EXL3_REPO=/path/to/exllamav3-py314 TRELLIS_CPU_RAM=1 MAX_MODEL_LEN=1048576 \
     docker/sm120/run-qwen4-5090.sh
   ```
