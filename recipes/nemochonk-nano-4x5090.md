---
id: nemochonk-nano-4x5090
model: mistralai/NemoChonk-Nano-95B-A7B-Preview
hardware: 4x RTX 5090 (32 GB, sm_120)
ghcr_image: ghcr.io/kacper-daftcode/vllm-moet:nemochonk-nano-r5
local_tag: vllm-moet-sm120:nemochonk-nano-r5
dockerfile: Dockerfile.sm120-nemochonk-1gpu
launcher: docker/sm120/run-nemochonk-nano.sh
hf_models:
  - mistralai/NemoChonk-Nano-95B-A7B-Preview
blog_url: https://thepiratelab.com/recipes/nemochonk-nano-4x5090
---

# Recipe: NemoChonk-Nano-95B-A7B (Mistral 5 Nano) on 4× RTX 5090

Mistral 5 Nano (`95.2B` total / `6.7B` active: 32 rank-3 Householder GDP layers, 8 DSA sparse-MQA
layers with top-2048 Lightning Indexer, 28 MXFP4 routed latent MoE layers with 512 experts top-10,
4 dense FFNs, 3-stream Wide Residual `H=3072`, Pixtral vision, and 3-token MTP, `58.94 GiB`
checkpoint) runs natively on **4× RTX 5090 (`sm_120`, 32 GB)** with **100% lossless BF16 trunk**,
**full 1M context (`1,088,979` GPU KV tokens = `1.04×` concurrency in VRAM)**, and zero external
host-RAM n-gram table.

- **Measured record (400 W cap, symmetric `4× x16` PCIe Gen5, TP=4):**
  - `SPEC_TOKENS=3` (balanced C=1 & high-acceptance code): **`207.7 steps/s` (`4.81 ms/step`,
    `+103.4%` vs stock SM120)**, **`523.9 tok/s`** `math_step`, **`463.4 / 461.2 tok/s`**
    `prime_check` / `code_fib`, **`414.6 tok/s`** Fraser greedy, **`375.2 tok/s`** Fraser sampled
    (`t=1.0, min_p=0.005`), **`827.2 tok/s`** C=4, **`1,114.8 tok/s`** C=8 (`1,291 tok/s` GSM8K),
    **`19.3K–19.8K tok/s`** cold prefill @ 47K.
  - `SPEC_TOKENS=2` (peak step rate & C=8/C=16 throughput): **`226.6 steps/s` (`4.41 ms/step`,
    `+121.9%` vs stock)**, **`530.8 tok/s`** `math_step`, **`848.4 tok/s`** C=4, **`1,146.3 tok/s`**
    C=8, **`1,391.9 tok/s`** C=16 (**`1,527.9 tok/s`** GSM8K-100 C=16 in `23.6 s`).
  - Quality: **GSM8K `98–99/100` (`98–99%`)**, **3/3 NIAH to `262K`**, Tool Calling & Pixtral
    Vision PASS, `0` NVRM Xids.
- **Deep dive:** [`docs/nemochonk-nano-sm120.md`](../docs/nemochonk-nano-sm120.md),
  [`docs/benchmarks/nemochonk-nano-5090-2026-12-18.md`](../docs/benchmarks/nemochonk-nano-5090-2026-12-18.md).

## 1. Pre-Flight Check

```bash
python3 tools/moet_preflight.py nemochonk-nano-4x5090 --disk-path /srv
# 4 FREE 32 GB RTX 5090 cards required (~17.4 GiB weights + ~6.0 GiB GPU KV = ~29.7 GiB/card)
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

Fallback (local source build, ~3–5 min after base image pull):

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

Maxed-out 4×5090 SM120 stack (`100% BF16 trunk`, `1M ctx`, Pixtral vision, lossless `nvfp4` draft
`lm_head`, Zero-Plane target `lm_head`, `SPEC_TOKENS=3`):

```bash
GPUS=0,1,2,3 TP=4 PORT=8012 BIND="" SERVED=1 SPEC_TOKENS=3 \
  QUANTIZATION=mistral_bf16_mxfp4_mxfp8_routed_experts \
  ZPLANE_BF16=0 ZPLANE_LMHEAD=1 DRAFT_LMHEAD_QUANT=nvfp4 \
  MAX_MODEL_LEN=1048576 MAX_NUM_SEQS=16 MAX_NUM_BATCHED_TOKENS=8192 GPU_MEM_UTIL=0.95 \
  IMAGE="$IMAGE" MODEL_DIR="$MODEL_DIR" \
  docker/sm120/run-nemochonk-nano.sh
```

For peak step rate (`226.6 steps/s`, `530.8 tok/s` math) and peak C=8/C=16 aggregate (`1,146 / 1,392
tok/s`), pass `SPEC_TOKENS=2`.

## 5. Post-Deploy Verification Gate

```bash
python3 tools/moet_verify.py nemochonk-nano-4x5090 --url http://127.0.0.1:8012 --container nemochonk-nano
```

Expected: `1,088,979` GPU KV tokens (`1.04×` concurrency at `1,048,576` max context), `P2P AR H=3072`
& `H=768` `64/64` bit-exact, `Quantized a nvfp4 copy of the lm_head`, `0` fatal/Xid lines.

## 6. Known Gotchas

- **Use `QUANTIZATION=mistral_bf16_mxfp4_mxfp8_routed_experts` (default in `run-nemochonk-nano.sh`)**:
  Nano's checkpoint stores its trunk in BF16 alongside optional FP8 block scales; the default auto
  mode routes 88 projections through `FlashInferCutlassMxfp8LinearKernel` (`15.6 µs`/call vs `4.8 µs`
  for SM120 cuBLAS BF16 at `M=4`), costing `~1.77 ms/step`. Serving the BF16 trunk directly is both
  faster (`+22%` steps/s) and lossless.
- **Keep `ZPLANE_BF16=0` and `ZPLANE_LMHEAD=1`**: Nano's smaller `[2304, 3072]` trunk projections
  run faster on cuBLAS SM120 than Zero-Plane 12+4 while saving `~1 GiB/card` of raw-weight copy for
  the 1M KV pool; `ZPLANE_LMHEAD=1` remains beneficial on the large `403 MB` target `lm_head`.
- **Consumer RTX 5090 P2P**: requires `nvidia-smi topo -p2p r` all `OK` (via `rtx-p2p`) and
  `NCCL_P2P_LEVEL=SYS` (set automatically by the launcher).
