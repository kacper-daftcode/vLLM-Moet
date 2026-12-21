---
id: nemochonk-flash-2xpro6000
model: mistralai/NemoChonk-Flash-422B-A24B-Preview
hardware: 2x RTX PRO 6000 Blackwell (96 GB, sm_120, >=256 GB RAM, AVX-512)
ghcr_image: ghcr.io/kacper-daftcode/vllm-moet:nemochonk-flash-r13
local_tag: vllm-moet-sm120:nemochonk-flash-r13
dockerfile: Dockerfile.sm120-nemochonk-flash-pro6000
launcher: docker/sm120/run-nemochonk-flash-2gpu-turbo.sh
hf_models:
  - mistralai/NemoChonk-Flash-422B-A24B-Preview
  - thepiratelab/NemoChonk-Flash-422B-A24B-EXL3-Trunk-d7v6
blog_url: https://thepiratelab.com/recipes/nemochonk-flash-2xpro6000
---

# Recipe: NemoChonk-Flash-422B-A24B (Mistral 5 Flash) Hybrid-Turbo on 2× RTX PRO 6000

Serves the full `422B-A24B` Mistral 5 Flash model (**Pixtral Vision, MTP `k=3`, every routed expert
in the checkpoint's native MXFP4**) on **two 96 GB RTX PRO 6000s (`sm_120`, TP=2, `86.88 GiB/card`)**
and a host with `>= 256 GiB` of RAM and AVX-512 VNNI. The `206.39 GiB` of routed experts do not fit
two cards: the GPUs keep 14,208 of the 18,944 experts resident (`SLOTS=384`, `320–480` per layer,
`77.40 GiB/card`), which serves **`99.63%`** of the expert calls in decode. A miss is computed on
rank 0's AVX-512 VNNI CPU tier while both GPUs run the layer's mixer and resident experts, and is
added before the TP=2 P2P all-reduce. Rank 1 reads its half of the store on demand, so the host
holds the store once. The trunk is the EXL3 `7/6-bpw` pack of the `4×` recipe.

- **Measured record (`nemochonk-flash-r13`, `400 W` cap, GDDR7 `+5000` clock offset, `SLOTS=384`, MTP `k=3`, Vision ON, `0` Xids — best results, all certified on `r13`):**
  - **`PROFILE=fp8` (default, `393K` ctx, `503,316` GPU KV):** **`237.3 tok/s`** `math_step` (peak
    `81.3 steps/s`), **`212.9`** `prime_check`, **`205.5`** `code_fib`, **`172.4`** Fraser greedy,
    **`168.8`** Fraser sampled, **`314.5 tok/s`** C=4 (`119.9` per request), **`378.9 tok/s`** C=8
    (`69.9` per request, `150.2` batch steps/s), **`2.11K tok/s`** cold prefill at 187K tokens
    (`1.95K` at 47K, `1.37K` at 7K); **GSM8K-100 `99/100 (99.0%)`** (`283.8 tok/s` C=8), hit rate
    **`99.63%`** over `28.4M` expert calls (`gpu_wait = 0 µs`), **2/2 NIAH (`32.8K / 134.4K`) PASS**,
    **Pixtral Vision (`1.43s`) & Tool Calling (`1.71s`) PASS**, **`KL = 0.00311`** (`top1 = 97.11%`,
    `code = 100.0%`).
  - **`PROFILE=1m` (native `1M` ctx, `1,359,159` tokens of `trellis-kv` in Cold-RAM UVA, `4.68 GiB`
    RAM per rank):** **`239.0 tok/s`** `math_step` (`79.0 steps/s`), **`204.4`** `code_fib`,
    **`177.2`** `prime_check`, **`156.6` / `160.4`** Fraser greedy / sampled, **`290.6 tok/s`** C=4
    (`108.4` per request), **`KL = 0.00331`** (`top1 = 96.91%`), **2/2 NIAH (`32.8K / 268.8K`) PASS**.
- **Deep dive:** [`docs/nemochonk-flash-pro6000-sm120.md`](../docs/nemochonk-flash-pro6000-sm120.md),
  [`docs/benchmarks/nemochonk-flash-422b-pro6000-2026-12-19.md`](../docs/benchmarks/nemochonk-flash-422b-pro6000-2026-12-19.md).

## 1. Pre-Flight Check

```bash
python3 tools/moet_preflight.py nemochonk-flash-2xpro6000 --disk-path /srv
# 2 FREE 96 GB cards required (86.88 GiB per card with the resident expert pool)
nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv
nvidia-smi topo -p2p r
# Host CPU: AVX-512 VNNI (AMD Zen 4/5 EPYC / Threadripper PRO or Intel Sapphire/Emerald Rapids)
grep -m1 -o 'avx512_vnni' /proc/cpuinfo
# Host RAM >= 256 GiB (~215 GiB used by the expert store); disk >= 540 GB
free -g && df -h /srv
```

## 2. Get the Image

Primary (pre-built GHCR image, shared with the `4×` and `1× RTX PRO 6000` recipes; it carries the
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
records, byte for byte as in the official checkpoint. The `1× RTX PRO 6000` recipe uses the same
store and the same EXL3 pack.

## 4. Launch

```bash
# Default: 393K context, FP8 KV in VRAM (503K tokens), the fastest profile:
GPUS=0,1 PROFILE=fp8 IMAGE="$IMAGE" MODEL_DIR="$MODEL_DIR" EXL3_DIR="$EXL3_DIR" STORE_DIR="$STORE_DIR" \
  docker/sm120/run-nemochonk-flash-2gpu-turbo.sh

# 524K context in VRAM (4-bit trellis-kv):
GPUS=0,1 PROFILE=vram512k IMAGE="$IMAGE" MODEL_DIR="$MODEL_DIR" EXL3_DIR="$EXL3_DIR" STORE_DIR="$STORE_DIR" \
  docker/sm120/run-nemochonk-flash-2gpu-turbo.sh

# Native 1M context (trellis-kv in Cold-RAM UVA, 1.36M tokens, 4.68 GiB host RAM per rank):
GPUS=0,1 PROFILE=1m IMAGE="$IMAGE" MODEL_DIR="$MODEL_DIR" EXL3_DIR="$EXL3_DIR" STORE_DIR="$STORE_DIR" \
  docker/sm120/run-nemochonk-flash-2gpu-turbo.sh
```

The launcher binds `127.0.0.1:8025` by default; pass `BIND=""` to expose `0.0.0.0:8025`. Set
`CPUSET` to the CPUs of the NUMA node of `GPUS`: the CPU tier takes its dispatcher and up to 60
workers from the container's CPU set (`POOL_CPUS` takes a comma-separated list of CPU indices if
overriding).

## 5. Post-Deploy Verification Gate

```bash
python3 tools/moet_verify.py nemochonk-flash-2xpro6000 --url http://127.0.0.1:8025 --container nemochonk-flash-2gpu-turbo
docker logs nemochonk-flash-2gpu-turbo 2>&1 | grep -E "Model loading|GPU KV cache size|FlashHybrid" | tail -n 12
```

Expected: `Model loading took 86.88 GiB`, `GPU KV cache size: 503,316` (`fp8`) or `1,359,159`
(`1m`), `[FlashHybrid] CPU tier dispatcher + ... workers STARTED (37 layers)`, a
`[FlashHybrid KPI ...] hit=0.99..` line under load, `0` fatal/Xid lines.

## 6. Known Gotchas

- **The measured figures are at a `400 W` power cap with a GDDR7 clock offset of `+5000`**
  (`16,501 MHz`). Both are host settings, not part of the image or the launcher.
- **Decode speed follows the expert hit rate.** The resident pool starts from a measured placement
  and adapts by lockstep LRU promotions, so the first request on a new workload warms the pool
  before reaching steady-state speed (`74–81 steps/s`).
- **Host RAM:** the store is mapped once and served from the page cache (`~215 GiB` in use), which
  is why the recipe asks for `>= 256 GiB`.
- **The launcher sets `--ulimit memlock=-1:-1`** for the pinned host-RAM `tok_embeddings`
  (`2.75 GiB`), the bounce buffers of the store and, with `PROFILE=1m`, the Cold-RAM `trellis-kv` slab.
- **Prefix caching is off** in this launcher (`--no-enable-prefix-caching`).
