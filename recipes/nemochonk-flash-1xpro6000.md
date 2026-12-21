---
id: nemochonk-flash-1xpro6000
model: mistralai/NemoChonk-Flash-422B-A24B-Preview
hardware: 1x RTX PRO 6000 Blackwell (96 GB, sm_120, >=256 GB RAM, AVX-512)
ghcr_image: ghcr.io/kacper-daftcode/vllm-moet:nemochonk-flash-r13
local_tag: vllm-moet-sm120:nemochonk-flash-r13
dockerfile: Dockerfile.sm120-nemochonk-flash-pro6000
launcher: docker/sm120/run-nemochonk-flash-1gpu.sh
hf_models:
  - mistralai/NemoChonk-Flash-422B-A24B-Preview
  - thepiratelab/NemoChonk-Flash-422B-A24B-EXL3-Trunk-d7v6
blog_url: https://thepiratelab.com/recipes/nemochonk-flash-1xpro6000
---

# Recipe: NemoChonk-Flash-422B-A24B (Mistral 5 Flash) MoET Hybrid on 1× RTX PRO 6000

Serves the full `422B-A24B` Mistral 5 Flash model (**Pixtral Vision, MTP `k=2`, every routed expert
in the checkpoint's native MXFP4**) on **a single 96 GB RTX PRO 6000 (`sm_120`, TP=1, `88.75 GiB`)**
and a host with `>= 256 GiB` of RAM and AVX-512 VNNI. The GPU keeps 6,656 of the 18,944 routed
experts resident (`SLOTS=180`, `120–272` per layer, `72.52 GiB`), which serves **`91.6%`** of the
expert calls in decode; the rest are computed by the AVX-512 VNNI CPU tier from the `206.39 GiB`
store in host RAM while the GPU runs the layer's mixer and resident experts. The trunk is the EXL3
`7/6-bpw` pack of the `4×` recipe, `tok_embeddings` sit in host RAM, and the KV cache is 4-bit
`trellis-kv`: `574K` tokens in VRAM, or `1.22M` in Cold-RAM UVA for a native 1M context.

- **Measured record (`nemochonk-flash-r13`, `400 W` cap, GDDR7 `+5000` clock offset, `SLOTS=180`, MTP `k=2`, Vision ON, `0` Xids — best results, all certified on `r13`):**
  - **`PROFILE=vram512k` (default, `524K` ctx, `574,050` tokens of `trellis-kv` in VRAM):**
    **`88.4 tok/s`** `math_step` (`34.0 steps/s`), **`60.2`** `code_fib`, **`57.3`** Fraser greedy,
    **`58.7`** Fraser sampled, **`55.4`** `prime_check`, **`59.1 tok/s`** C=2 (`37.8` per request;
    `52.6 tok/s` on GSM8K-100 C=2), **`710 tok/s`** cold prefill at 47K (`544` at 7K); **GSM8K-100
    `99/100 (99.0%)`** (identical single miss as 4× official BF16), hit rate **`91.6%`** over
    `20.0M` expert calls, **2/2 NIAH (`32.8K / 134.4K`) PASS**, **Pixtral Vision (`2.28s`) & Tool
    Calling (`3.71s`) PASS**, **`KL = 0.00440`** (`top1 = 97.53%`, `code = 100.0%`).
  - **`PROFILE=speed` (`262K` ctx, `276,218` FP8 tokens):** **`92.3 tok/s`** `math_step`,
    **`61.9`** Fraser greedy, **`58.0`** Fraser sampled, **`56.3`** `prime_check`, **`54.5`**
    `code_fib`, **`55.1 tok/s`** C=2 (`36.5` per request), **`737 tok/s`** cold prefill at 47K,
    **`KL = 0.00341`** (`top1 = 97.32%`).
  - **`PROFILE=1m` (native `1M` ctx, `1,219,595` tokens in Cold-RAM UVA, `4.33 GiB` host RAM):**
    **`89.5 tok/s`** `math_step` (`35.2 steps/s`), **`58.2`** Fraser sampled, **`56.3`**
    `prime_check`, **`55.1`** Fraser greedy, **`54.7`** `code_fib`, **`52.6 tok/s`** C=2,
    **32.8K NIAH PASS**, **`KL = 0.00401`** (`top1 = 96.70%`, `code = 100.0%`).
- **Deep dive:** [`docs/nemochonk-flash-pro6000-sm120.md`](../docs/nemochonk-flash-pro6000-sm120.md),
  [`docs/benchmarks/nemochonk-flash-422b-pro6000-2026-12-19.md`](../docs/benchmarks/nemochonk-flash-422b-pro6000-2026-12-19.md).

## 1. Pre-Flight Check

```bash
python3 tools/moet_preflight.py nemochonk-flash-1xpro6000 --disk-path /srv
# 1 FREE 96 GB card (88.75 GiB with the resident expert pool)
nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv
# Host CPU: AVX-512 VNNI (AMD Zen 4/5 EPYC / Threadripper PRO or Intel Sapphire/Emerald Rapids)
grep -m1 -o 'avx512_vnni' /proc/cpuinfo
# Host RAM >= 256 GiB (~215 GiB used by the expert store); disk >= 540 GB
free -g && df -h /srv
```

## 2. Get the Image

Primary (pre-built GHCR image, shared with the `4×` and `2× RTX PRO 6000` recipes; it carries the
post-compile `sasskit` patch of five kernel libraries):

```bash
export IMAGE=ghcr.io/kacper-daftcode/vllm-moet:nemochonk-flash-r13
docker pull "$IMAGE"
```

Fallback (build locally from source, without the post-compile `sasskit` patch):

```bash
export IMAGE=vllm-moet-sm120:nemochonk-flash-r13
DOCKER_BUILDKIT=1 docker build -f Dockerfile.sm120-nemochonk-flash-pro6000 \
  --build-arg BASE_IMAGE=ghcr.io/kacper-daftcode/vllm-moet:nemochonk-r8 \
  --build-arg EXL3_IMAGE=ghcr.io/kacper-daftcode/vllm-moet:qwen4-exl3-tkv-r1 \
  -t "$IMAGE" .
```

## 3. Download the Model & EXL3 Pack, Build the Expert Store

```bash
export MODEL_DIR=/srv/models/NemoChonk-Flash-422B-A24B-Preview
export EXL3_DIR=/srv/models/NemoChonk-Flash-422B-A24B-EXL3-Trunk-d7v6
export STORE_DIR=/srv/nemochonk-flash-hybrid/store
hf download mistralai/NemoChonk-Flash-422B-A24B-Preview --local-dir "$MODEL_DIR"
hf download thepiratelab/NemoChonk-Flash-422B-A24B-EXL3-Trunk-d7v6 --local-dir "$EXL3_DIR"
python3 tools/nemochonk_sm120/flash_pro6000/build_flash_store.py \
  --model-dir "$MODEL_DIR" --store-dir "$STORE_DIR"
```

`STORE_DIR` holds `layer00.bin..layer36.bin`: the `206.39 GiB` of routed experts as contiguous
records, byte for byte as in the official checkpoint. The `2× RTX PRO 6000` recipe uses the same
store and the same EXL3 pack.

## 4. Launch

```bash
# Default: 524K context in VRAM (574K tokens of 4-bit trellis-kv):
GPU=0 PROFILE=vram512k IMAGE="$IMAGE" MODEL_DIR="$MODEL_DIR" EXL3_DIR="$EXL3_DIR" STORE_DIR="$STORE_DIR" \
  docker/sm120/run-nemochonk-flash-1gpu.sh

# 262K context with an FP8 KV cache (fastest C=1 decode & prefill):
GPU=0 PROFILE=speed IMAGE="$IMAGE" MODEL_DIR="$MODEL_DIR" EXL3_DIR="$EXL3_DIR" STORE_DIR="$STORE_DIR" \
  docker/sm120/run-nemochonk-flash-1gpu.sh

# Native 1M context (trellis-kv in Cold-RAM UVA, 1.22M tokens, 4.33 GiB host RAM):
GPU=0 PROFILE=1m IMAGE="$IMAGE" MODEL_DIR="$MODEL_DIR" EXL3_DIR="$EXL3_DIR" STORE_DIR="$STORE_DIR" \
  docker/sm120/run-nemochonk-flash-1gpu.sh
```

The launcher binds `127.0.0.1:8026` by default; pass `BIND=""` to expose `0.0.0.0:8026`. Set
`CPUSET` to the CPUs of the NUMA node of the GPU: the CPU tier takes its dispatcher and up to 60
workers from the container's CPU set (`POOL_CPUS` takes a comma-separated list of CPU indices if
overriding).

## 5. Post-Deploy Verification Gate

```bash
python3 tools/moet_verify.py nemochonk-flash-1xpro6000 --url http://127.0.0.1:8026 --container nemochonk-flash-1gpu
docker logs nemochonk-flash-1gpu 2>&1 | grep -E "Model loading|GPU KV cache size|SPARSE_MQA|FlashHybrid" | tail -n 12
```

Expected: `Model loading took 88.75–88.79 GiB`, `GPU KV cache size: 574,050` (`vram512k`) /
`276,218` (`speed`) / `1,219,595` (`1m`), `[FlashHybrid] CPU tier dispatcher + ... workers STARTED
(37 layers)`, `0` fatal/Xid lines.

## 6. Known Gotchas

- **The measured figures are at a `400 W` power cap with a GDDR7 clock offset of `+5000`**
  (`16,501 MHz`). Both are host settings, not part of the image or the launcher.
- **Two sequences at most** (`MAX_NUM_SEQS=2`): the CPU tier's work grows with the number of distinct
  cold experts in a step.
- **Prefill chunk size:** `MAX_NUM_BATCHED_TOKENS=2048` is the default across all three profiles to
  leave headroom below 96 GiB during chunked GDP prefill.
- **Host RAM:** the store is served from the page cache (`~215 GiB` in use), which is why the recipe
  asks for `>= 256 GiB`.
- **Prefix caching is off** in this launcher (`--no-enable-prefix-caching`).
