---
id: nemochonk-flash-1xpro6000
model: mistralai/NemoChonk-Flash-422B-A24B-Preview
hardware: 1x RTX PRO 6000 Blackwell (96 GB, sm_120, >=256 GB RAM, AVX-512)
local_tag: vllm-moet-sm120:nemochonk-flash-r13
dockerfile: Dockerfile.sm120-nemochonk-flash-pro6000
launcher: docker/sm120/run-nemochonk-flash-1gpu.sh
hf_models:
  - mistralai/NemoChonk-Flash-422B-A24B-Preview
---

# Recipe: NemoChonk-Flash-422B-A24B MoET Hybrid on 1× RTX PRO 6000

Serves the full `422B-A24B` Mistral 5 Flash model (**with Pixtral Vision**, **autoregressive MTP `k=2`**, and **100% native lossless MXFP4 routed experts**) on a **single 96 GB RTX PRO 6000** + `>= 256 GiB` AVX-512 host RAM via TP=1 MoET Hybrid (`SLOTS=180/512` = `72.52 GiB` hot resident GPU pool + Zen 5 512-bit AVX-512 VNNI CPU tier hidden behind `shortcut_moe`), EXL3 `7/6-bpw` trunk (`12.83 GiB`) + 277 `cubit` SM120 direct SASS cubins, zero-VRAM UVA `tok_embeddings`, and 4-bit L=12 `trellis-kv` V2 supporting **`574K` context 100% in VRAM** or **native `1M` (`1.22M` tokens) in Cold-RAM UVA**.

- **Measured record (`nemochonk-flash-r13`, 1× PRO 6000, 400 W cap, `SLOTS=180`, MTP `k=2`, Vision ON, `0` Xids):**
  - **`PROFILE=vram512k` (default, `524K` ctx, `574,050` VRAM `trellis-kv`):** **`86.0 tok/s`** (best **`88.4 tok/s`**, `33.0 steps/s`, **`+10.5%`** vs `r9` `80.0 tok/s`), **`50.4 / 51.2`** (best `54.8 / 53.9`) `prime_check / code_fib`, **`54.0 / 54.6`** Fraser greedy / sampled, **`KL = 0.00486` (`top1 = 97.73%`, `code = 100.00%`)**, Tools PASS (`r9` baseline also certified 2/2 NIAH `32K & 134K` & Pixtral Vision PASS).
  - **`PROFILE=speed` (`262K` ctx, `276,218` FP8 VRAM KV, `batch=4096`, `r9`):** **`79.7 tok/s`** `math_step` (`28.6 steps/s`), **`52.8 tok/s`** Fraser sampled, **`1,120 tok/s`** cold prefill (`32K`), `hit = 90.31%`, **`gpu_wait = 6 µs`**.
  - **`PROFILE=1m` (native `1M` ctx, `1,219,595` Cold-RAM UVA `trellis-kv`, `4.33 GiB` UVA RAM, `r9`):** **`63.3 tok/s`** `math_step`, **`51.6 tok/s`** Fraser sampled, **32K NIAH PASS**, `gpu_wait = 21 µs`.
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
# Default — 524K context 100% in GPU VRAM (574K trellis-kv, 80 tok/s, 134K NIAH PASS):
GPU=0 PROFILE=vram512k MODEL_DIR="$MODEL_DIR" EXL3_DIR="$EXL3_DIR" STORE_DIR="$STORE_DIR" \
  docker/sm120/run-nemochonk-flash-1gpu.sh

# Speed — 262K FP8 VRAM KV (1,120 tok/s cold prefill, 6 us gpu_wait):
GPU=0 PROFILE=speed MODEL_DIR="$MODEL_DIR" EXL3_DIR="$EXL3_DIR" STORE_DIR="$STORE_DIR" \
  docker/sm120/run-nemochonk-flash-1gpu.sh

# Native 1M context (1.22M Cold-RAM UVA trellis-kv, 4.33 GiB UVA RAM):
GPU=0 PROFILE=1m MODEL_DIR="$MODEL_DIR" EXL3_DIR="$EXL3_DIR" STORE_DIR="$STORE_DIR" \
  docker/sm120/run-nemochonk-flash-1gpu.sh
```

## 3. Verification Gate

```bash
curl -sf http://127.0.0.1:8026/v1/models | jq .
docker logs nemochonk-flash-1gpu 2>&1 | grep -E "Model loading|GPU KV cache size|SPARSE_MQA|FlashHybrid" | tail -n 12
```

Expected: `Model loading took 88.03–88.08 GiB` (~14 s), `GPU KV cache size: 574,050` (`vram512k`) / `276,218` (`speed`) / `1,219,595` (`1m`), `[FlashHybrid] CPU tier dispatcher + ... workers STARTED (37 layers)`, `0` Xids.
