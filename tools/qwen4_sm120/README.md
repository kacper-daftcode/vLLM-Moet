# `tools/qwen4_sm120/` — Qwen4-35B-A3B (EXL3 MUL1 + `trellis-kv` QSA) on 1× RTX 5090 (`sm_120`)

Quantizes `Qwen/Qwen4-35B-A3B` BF16 to EXL3 (MUL1, routed experts + 6/7-bpw dense Linears + ViT +
MTP3) and serves it on a single 32 GB RTX 5090 with a 4-bit L=12 trellis-coded QSA KV cache
(`--kv-cache-dtype trellis`, 132 B/vector = 5.16 KiB/token across the 10 trunk QSA layers) and the
41 GB lossless BF16 PLE n-gram table offloaded to pinned host RAM via UVA (`VLLM_PLE_CPU_OFFLOAD=1`).

## Components

| path | role | switch |
|---|---|---|
| `recipes/qwen4-35b-a3b-exl3-{4.75,5.00,5.50,5.75}-d6.yaml`, `5.75-d7.yaml` | EXL3 MUL1 per-layer recipes: routed experts at 4.75–5.75 bpw (`5.75-d7`: 30× K=6 + 10× K=5 routed, 7-bpw dense Linears, 6-bpw `lm_head` + ViT, 5-bpw MTP) | `-rcp` in `convert_qwen4_exl3.sh` |
| `convert_qwen4_exl3.sh` | Resumable BF16 → EXL3 conversion driver using upstream `exllamav3` (`dev`) with `-mae` affinity Hessian and `-ngf` n-gram reuse | `GPU`, `RECIPE`, `MTP_BITS`, `NGRAM_FILE` |
| `trellis_kv_qsa/trellis_kv_qsa.cu`, `__init__.py` | SM120 CUDA extension: fused FWHT-256 + fp16 RMS + exact L=12 K=4 Viterbi paged KV writer (46 regs, 0 spills, 64 MiB scratch) + GQA-8 amortized QSA sparse paged attention (`0` stack frame, `0` spills) using `lloyd_kv12a.f32` | `--kv-cache-dtype trellis` |
| `patch_qsa_trellis_kv.py` | Anchored, idempotent vLLM patcher wiring `--kv-cache-dtype trellis` into `vllm/models/qwen4_exp/nvidia/qsa.py`, `config/cache.py`, `utils/torch_utils.py`, `v1/kv_cache_interface.py`, `model_executor/warmup/qwen4_exp_qsa_warmup.py` | baked into `Dockerfile.sm120-qwen4` |
| `exl3_vllm/` (`exl3_ckpt_qwen4.py`, `exl3_qwen4_linear.py`, `exl3_qwen4_moe.py`, `exl3_quant_config.py`) | `@register_quantization_config("exl3")` plugin for vLLM: mmap-loads EXL3 dense shards (`BC_LinearEXL3` + fused reconstruct) and routed MoE experts (`exl3_moe_coop` CUDA-graph decode + `exl3_moe` prefill) | `--quantization exl3`, `VLLM_MOET_EXL3_CKPT` |
| `patch_exl3_qwen4.py` | Anchored, idempotent vLLM patcher registering `exl3` quantization and enabling EXL3 `ParallelLMHead` on both trunk and MTP | baked into `Dockerfile.sm120-qwen4` |
| `sass/build_qwen4_cubins.py`, `sass/out/*.cubin` | Generates `CUBIT_VERIFY=1`-verified SM120 SASS decode-wave cubins for `H=2048, I=512` (`uk5/dk5`, `uk6/dk6`, `regcount=64`, `0` RAW/WAR/recycle hazards) | SM120 direct SASS acceleration |
| `make_hybrid_base.py` | Zero-copy symlink base dir filtering BF16 routed/dense weights out of `model.safetensors.index.json` while keeping unquantized tensors and 128 lossless BF16 PLE shards | `MODEL_DIR` |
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

## Live Baseline on 1× RTX 5090 (`5.75-d7` + `trellis-kv` + MTP3 + ViT, before SM120 SASS routing)

- **VRAM**: `25.92 GiB` weights + `2.25 GiB` `trellis-kv` (`296,985` tokens = `262K` ctx @ 1.13× concurrency) + `0.33 GiB` CUDA graphs = `31,846 / 32,607 MiB` peak.
- **C=1 decode (MTP3, 2.49 tok/step)**: `202.4 tok/s` (code), `212.8 tok/s` (thinking).
- **C=4 concurrent decode (MTP3)**: `591.5 tok/s` aggregate (`147.9 tok/s/stream`).
- **203.6K Needle-in-a-haystack (`trellis-kv`)**: `3,542 tok/s` cold prefill (57.5 s), exact needle retrieval PASS, `125.2 tok/s` cached decode @ 203.6K.
- **Vision (6-bpw ViT)** & **Tool calling (`qwen4`)**: PASS.

## Quick Workflow

1. **Convert BF16 → EXL3 (1× RTX 5090)**:
   ```bash
   GPU=0 IN_DIR=/path/to/Qwen4-35B-A3B EXL3_DIR=/path/to/exllamav3-dev \
     RECIPE=5.75-d7 MTP_BITS=5 tools/qwen4_sm120/convert_qwen4_exl3.sh
   ```
2. **Verify FP8-quality gate (KL / top-1 vs BF16 & official FP8, `trellis-kv` vs NVFP4 KV)**:
   ```bash
   python3 tools/qwen4_sm120/kl_yardstick_qwen4.py score-hf --model-dir /path/to/Qwen4-35B-A3B --tokens corpus.pt --stream --out bf16.pt
   python3 tools/qwen4_sm120/kl_yardstick_qwen4.py score-hf --model-dir /path/to/Qwen4-35B-A3B --tokens corpus.pt --stream --sim-w fp8b128 --teacher bf16.pt --out fp8.pt
   python3 tools/qwen4_sm120/kl_yardstick_qwen4.py score --model-dir /path/to/Qwen4-35B-A3B-exl3-5.75-d7 --tokens corpus.pt --sim-kv trellis --teacher bf16.pt --out exl3_575_tkv.pt
   python3 tools/qwen4_sm120/kl_yardstick_qwen4.py compare --teacher bf16.pt --ref fp8.pt exl3_575_tkv.pt
   ```
3. **Create zero-copy hybrid base, build image, serve on 1× RTX 5090**:
   ```bash
   python3 tools/qwen4_sm120/make_hybrid_base.py --bf16-dir /path/to/Qwen4-35B-A3B --out-dir /path/to/Qwen4-35B-A3B-hybrid-base --skip-dense
   DOCKER_BUILDKIT=1 docker build -f Dockerfile.sm120-qwen4 -t vllm-moet-sm120:qwen4-exl3-tkv .
   GPUS=0 MODEL_DIR=/path/to/Qwen4-35B-A3B-hybrid-base EXL3_CKPT_DIR=/path/to/Qwen4-35B-A3B-exl3-5.75-d7 \
     EXL3_REPO=/path/to/exllamav3-py314 KV_CACHE_MEMORY=2300M MAX_MODEL_LEN=262144 \
     docker/sm120/run-qwen4-5090.sh
   ```
