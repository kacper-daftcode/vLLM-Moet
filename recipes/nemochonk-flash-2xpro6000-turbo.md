---
id: nemochonk-flash-2xpro6000-turbo
model: mistralai/NemoChonk-Flash-422B-A24B-Preview
hardware: 2x RTX PRO 6000 Blackwell (96 GB, sm_120, >=256 GB RAM, AVX-512)
local_tag: vllm-moet-sm120:nemochonk-flash-r13
dockerfile: Dockerfile.sm120-nemochonk-flash-pro6000
launcher: docker/sm120/run-nemochonk-flash-2gpu-turbo.sh
hf_models:
  - mistralai/NemoChonk-Flash-422B-A24B-Preview
---

# Recipe: NemoChonk-Flash-422B-A24B Hybrid-Turbo on 2× RTX PRO 6000

Serves the full `422B-A24B` Mistral 5 Flash model (**with Pixtral Vision**, **MTP `k=3`**, and **100% native lossless MXFP4 routed experts**) on **two 96 GB RTX PRO 6000s (`sm_120`, TP=2, `86.01 GiB/card`)** + `>= 256 GiB` AVX-512 host RAM. Keeping `384/512` (`75%`) of routed experts resident in GPU VRAM (`77.40 GiB/card`) yields a **`99.54%` live decode hit rate** (`gpu_wait_us = 0 µs`), while the rare `~0.5%` miss executes on Rank 0's AVX-512 VNNI CPU pool hidden behind `shortcut_moe` and injects before the TP=2 PDL P2P All-Reduce. Rank 1 reads its `N/2=3584` shard without duplicating the `206.39 GiB` host store.

- **Measured record (`nemochonk-flash-r13`, 2× PRO 6000, 400 W cap, `SLOTS=384`, MTP `k=3`, Vision ON, `0` Xids):**
  - **`PROFILE=fp8` (default, `393K` ctx, `493,447` GPU KV):** **best `237.3 tok/s`** `math_step` (`+13.9%` vs `r9` `208.3 tok/s`; `76.3 steps/s` on `fraser_sampled`), **`175.2`** `code_fib`, **`144.9` (best `183.7`)** `prime_check`, **`146.3 / 146.8`** Fraser greedy / sampled, **`233.8 tok/s`** C=4 (`per-req 96.2`), **`KL = 0.00349` (`top1 = 97.11%`, `code = 99.36%`)**, Tools PASS (`r9` baseline also certified **GSM8K-100 `99/100`**, `hit = 99.54%`, 2/2 NIAH `32K/131K`, Vision PASS).
  - **`PROFILE=1m` (native `1M` ctx, `1,359,159` KV in Cold-RAM UVA `trellis-kv`, `4.68 GiB` RAM/rank):** **`165.4 tok/s`** `math_step` (`r9`), **`157.9 / 148.1`** `code_fib / prime_check`, **`KL = 0.00360`**, **268K NIAH PASS**.
- **Deep dive:** [`docs/nemochonk-flash-pro6000-sm120.md`](../docs/nemochonk-flash-pro6000-sm120.md), [`docs/benchmarks/nemochonk-flash-422b-pro6000-2026-12-19.md`](../docs/benchmarks/nemochonk-flash-422b-pro6000-2026-12-19.md).

## 1. Build Image & MXFP4 Expert Store

```bash
DOCKER_BUILDKIT=1 docker build -f Dockerfile.sm120-nemochonk-flash-pro6000 \
  -t vllm-moet-sm120:nemochonk-flash-r13 .

export MODEL_DIR=/srv/models/NemoChonk-Flash-422B-A24B-Preview
export EXL3_DIR=/srv/models/NemoChonk-Flash-422B-A24B-EXL3-Trunk-d7v6
export STORE_DIR=/srv/nemochonk-flash-hybrid/store
python3 tools/nemochonk_sm120/flash_pro6000/build_flash_store.py \
  --model-dir "$MODEL_DIR" --store-dir "$STORE_DIR"
```

## 2. Launch

```bash
# Default — 393K ctx, 493K FP8 VRAM KV (208 tok/s, 99.5% GPU hit rate, 99/100 GSM8K):
GPUS=0,1 PROFILE=fp8 MODEL_DIR="$MODEL_DIR" EXL3_DIR="$EXL3_DIR" STORE_DIR="$STORE_DIR" \
  docker/sm120/run-nemochonk-flash-2gpu-turbo.sh

# 524K ctx 100% in VRAM (4-bit trellis-kv):
GPUS=0,1 PROFILE=vram512k MODEL_DIR="$MODEL_DIR" EXL3_DIR="$EXL3_DIR" STORE_DIR="$STORE_DIR" \
  docker/sm120/run-nemochonk-flash-2gpu-turbo.sh

# Native 1M ctx (1.36M Cold-RAM UVA trellis-kv, 268K NIAH PASS):
GPUS=0,1 PROFILE=1m MODEL_DIR="$MODEL_DIR" EXL3_DIR="$EXL3_DIR" STORE_DIR="$STORE_DIR" \
  docker/sm120/run-nemochonk-flash-2gpu-turbo.sh
```

## 3. Verification Gate

```bash
curl -sf http://127.0.0.1:8025/v1/models | jq .
docker logs nemochonk-flash-2gpu-turbo 2>&1 | grep -E "Model loading|GPU KV cache size|FlashHybrid" | tail -n 12
```

Expected: `Model loading took 86.01 GiB` (~23 s), `GPU KV cache size: 493,447` (`fp8`) or `1,359,159` (`1m`), `[FlashHybrid] CPU tier dispatcher + ... workers STARTED (37 layers)`, `0` Xids.
