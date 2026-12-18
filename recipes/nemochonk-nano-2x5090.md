---
id: nemochonk-nano-2x5090
model: mistralai/NemoChonk-Nano-95B-A7B-Preview
hardware: 2x RTX 5090 (32 GB, sm_120)
ghcr_image: ghcr.io/kacper-daftcode/vllm-moet:nemochonk-nano-r5
local_tag: vllm-moet-sm120:nemochonk-nano-r5
dockerfile: Dockerfile.sm120-nemochonk-1gpu
launcher: docker/sm120/run-nemochonk-nano.sh
hf_models:
  - mistralai/NemoChonk-Nano-95B-A7B-Preview
blog_url: https://thepiratelab.com/recipes/nemochonk-nano-2x5090
---

# Recipe: NemoChonk-Nano-95B-A7B (Mistral 5 Nano) on 2× RTX 5090

Serves the full `95.2B-A7B` Mistral 5 Nano model (`55.9 GiB` language backbone + MTP) **100% resident
in 64 GB of VRAM (2× RTX 5090, `sm_120`, TP=2)** with **full autoregressive MTP speculative decoding**
and a native single-peer full-duplex PCIe Gen5 **TP=2 PDL P2P All-Reduce + Fused 3-Stream
Wide-Residual + P2P All-Gather** engine (`64/64` sizes bit-exact vs NCCL). Eliminating Mistral MTP's
`1.50 GiB` unused `embed_tokens`/`lm_head` placeholder spike fits the entire model + drafter into
`28.09–28.39 GiB/card` with zero CPU offloading and zero host-RAM n-gram table.

- **Measured record (400 W cap, `2× x16` PCIe Gen5, TP=2, `--language-model-only`):**
  - **Peak speed (`100% BF16 trunk`, `SPEC_TOKENS=2`, `57K` GPU KV):** **`153.8 steps/s` (`6.50 ms/step`,
    `+88.2%` vs stock SM120)**, **`392.9 tok/s`** `math_step` (`+90.1%`), **`310.1 / 299.2 tok/s`**
    `prime_check` / `code_fib`, **`254.4` / `275.6` pk tok/s** Fraser greedy / sampled, **`534.0 tok/s`** C=4.
  - **Balanced (`100% BF16 trunk`, `SPEC_TOKENS=3`, `57K` GPU KV):** **`135.5 steps/s`**, **`340.7 tok/s`**
    `math_step`, **`286.4 / 281.5`** `prime_check` / `code_fib`, **`258.5` / `274.4` pk** Fraser,
    **`13.4K tok/s`** cold prefill @ 47K, **GSM8K `99/100` (`99.0%`, `843.4 agg tok/s`)**, **2/2 NIAH**
    to `41K`, Tool Calling PASS (`0.33 s`), `0` Xids.
  - **Extended context (`MXFP8 trunk`, `SPEC_TOKENS=3`, `nvfp4` draft head, `93K` GPU KV / `65K+` ctx):**
    **`126.8 steps/s`**, **`323.3 tok/s`** `math_step`, **`517.7 tok/s`** C=4, **`12.8K tok/s`** cold
    prefill @ 47K, **GSM8K `99/100` (`99.0%`, `769.5 agg tok/s`)**, **2/2 NIAH** to `49K`, Tool Calling PASS.
- **Deep dive:** [`docs/nemochonk-sm120.md`](../docs/nemochonk-sm120.md),
  [`docs/benchmarks/nemochonk-nano-5090-2026-12-18.md`](../docs/benchmarks/nemochonk-nano-5090-2026-12-18.md).

## 1. Pre-Flight Check

```bash
python3 tools/moet_preflight.py nemochonk-nano-2x5090 --disk-path /srv
# 2 FREE 32 GB RTX 5090 cards required (~28.4 GiB weights + ~0.44-0.63 GiB KV)
nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv
nvidia-smi topo -p2p r
# Consumer RTX 5090 needs PCIe P2P enabled (https://github.com/kacper-daftcode/rtx-p2p)
free -g && df -h /srv
```

## 2. Get the Image

Primary (unified pre-built GHCR image shared across `1×`, `2×`, and `4× RTX 5090`):

```bash
export IMAGE=ghcr.io/kacper-daftcode/vllm-moet:nemochonk-nano-r5
docker pull "$IMAGE"
```

Fallback (build locally from source):

```bash
export IMAGE=vllm-moet-sm120:nemochonk-nano-r5
DOCKER_BUILDKIT=1 docker build -f Dockerfile.sm120-nemochonk -t vllm-moet-sm120:nemochonk-nano-r4 .
DOCKER_BUILDKIT=1 docker build -f Dockerfile.sm120-nemochonk-1gpu -t "$IMAGE" .
```

## 3. Download the Model

```bash
export MODEL_DIR=/srv/models/NemoChonk-Nano-95B-A7B-Preview
hf download mistralai/NemoChonk-Nano-95B-A7B-Preview --local-dir "$MODEL_DIR"
```

## 4. Launch

### Preset A — Peak Speed (100% BF16 trunk, MTP `k=2` → `392.9 tok/s`, `57K` GPU KV)

```bash
GPUS=0,1 TP=2 PORT=8012 BIND="" SERVED=1 SPEC_TOKENS=2 LANGUAGE_MODEL_ONLY=1 \
  QUANTIZATION=mistral_bf16_mxfp4_mxfp8_routed_experts \
  ZPLANE_BF16=0 ZPLANE_LMHEAD=0 DRAFT_LMHEAD_QUANT="" \
  MAX_MODEL_LEN=49152 MAX_NUM_SEQS=4 MAX_NUM_BATCHED_TOKENS=1024 \
  MAX_CUDAGRAPH_CAPTURE_SIZE=16 GPU_MEM_UTIL=0.95 \
  EXTRA_ARGS="--kv-cache-memory 440000000" \
  IMAGE="$IMAGE" MODEL_DIR="$MODEL_DIR" \
  docker/sm120/run-nemochonk-nano.sh
```

*(Pass `SPEC_TOKENS=3` for higher multi-token acceptance on long code generation: `340.7 tok/s` math,
`258.5 tok/s` Fraser greedy, GSM8K `99/100`.)*

### Preset B — Extended Context (`MXFP8` trunk, `93K` GPU KV / `65K` ctx, GSM8K `99/100`)

```bash
GPUS=0,1 TP=2 PORT=8012 BIND="" SERVED=1 SPEC_TOKENS=3 LANGUAGE_MODEL_ONLY=1 \
  QUANTIZATION="" ZPLANE_BF16=0 ZPLANE_LMHEAD=0 DRAFT_LMHEAD_QUANT=nvfp4 \
  MAX_MODEL_LEN=65536 MAX_NUM_SEQS=4 MAX_NUM_BATCHED_TOKENS=1024 \
  MAX_CUDAGRAPH_CAPTURE_SIZE=16 GPU_MEM_UTIL=0.95 \
  EXTRA_ARGS="--kv-cache-memory 680000000" \
  IMAGE="$IMAGE" MODEL_DIR="$MODEL_DIR" \
  docker/sm120/run-nemochonk-nano.sh
```

### Preset C — Turbo EXL3 7/6-bpw + `cubit` SASS + Pixtral Vision + `406K / 709K / 1.38M` KV (`540.6 tok/s`!)

Uses the same unified `nemochonk-nano-r5` image (`vllm-moet-sm120:nemochonk-nano-r5`, `25.94 GiB/card`,
100% GPU-resident 512/512 native MXFP4 experts + EXL3 7/6-bpw trunk with `cubit` SM120 direct SASS
`L2::evict_first` + zero-VRAM UVA `tok_embeddings`, **WITH Pixtral Vision**):

- **`PROFILE=fp8` (`406,493` GPU KV):** **`492.9 tok/s`** (`400 W` stock) / **`540.6 tok/s`** (`600 W OC`),
  **`460.2`** Fraser greedy (`+81%`), **`798.3`** C=4, **`1,056.6`** C=8, **`14.7K tok/s`** 31K PF, Vision OCR PASS.
- **`PROFILE=vram512k` (`709,089` GPU KV 100% in VRAM):** **`470.3 tok/s`** (`600 W OC`), **`996.9`** C=8, **262K NIAH PASS** (`24.4 s`, `10.7K tok/s`).
- **`PROFILE=1m` (`1,380,470` KV Cold-RAM UVA, `1.32× 1M`):** **`432.4 tok/s`** (`400 W` stock), `3.25 GiB` RAM/rank.

```bash
GPUS=0,1 PROFILE=fp8 MODEL_DIR="$MODEL_DIR" EXL3_DIR=/srv/models/NemoChonk-Nano-95B-A7B-EXL3-Trunk-d7v6 \
  docker/sm120/run-nemochonk-nano-2gpu-turbo.sh
```

## 5. Post-Deploy Verification Gate

```bash
python3 tools/moet_verify.py nemochonk-nano-2x5090 --url http://127.0.0.1:8012 --container nemochonk-nano
```

Expected: `Model loading took 28.09–28.39 GiB`, `TP2 P2P AR H=3072` & `H=768` `64/64` bit-exact,
`57,344` (Preset A) or `93,130` (Preset B) GPU KV tokens, `0` fatal/Xid lines.

## 6. Known Gotchas

- **`--language-model-only` is mandatory on 2× 32 GB**: skipping the `3.08 GiB` Pixtral vision
  encoder is required to leave room for KV cache and CUDA graphs inside 64 GB total VRAM.
- **Pass explicit `--kv-cache-memory`**: with < 1 GiB headroom after weights, vLLM's extensible KV
  auto-sizer leaves an overly conservative safety margin (`0` blocks). Explicit `--kv-cache-memory`
  (`440 MB` for BF16 trunk / `680 MB` for MXFP8 trunk) sizes KV deterministically and fits cleanly.
- **Keep `ZPLANE_LMHEAD=0` and `ZPLANE_BF16=0`** on 2×5090 to avoid Zero-Plane's raw-weight copy.
