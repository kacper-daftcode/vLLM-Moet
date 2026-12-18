---
id: nemochonk-nano-1x5090
model: mistralai/NemoChonk-Nano-95B-A7B-Preview
hardware: 1x RTX 5090 (32 GB, sm_120, >=64 GB RAM, AVX-512)
ghcr_image: ghcr.io/kacper-daftcode/vllm-moet:nemochonk-nano-r5
local_tag: vllm-moet-sm120:nemochonk-nano-r5
dockerfile: Dockerfile.sm120-nemochonk-1gpu
launcher: docker/sm120/run-nemochonk-nano-1gpu.sh
hf_models:
  - mistralai/NemoChonk-Nano-95B-A7B-Preview
  - thepiratelab/NemoChonk-Nano-95B-A7B-EXL3-Trunk-d7v6
blog_url: https://thepiratelab.com/recipes/nemochonk-nano-1x5090
---

# Recipe: NemoChonk-Nano-95B-A7B (Mistral 5 Nano) on 1× RTX 5090

Serves the full `95.2B-A7B` Mistral 5 Nano model (**AA Intelligence Index v5.0.2 = `35.7`**,
**with Pixtral Vision**, **full autoregressive MTP `k=2`**, and **100% lossless native MXFP4 routed
experts**) on a **single 32 GB RTX 5090** + `>= 64 GiB` AVX-512 host RAM via MoET Hybrid GPU+CPU
routing, `shortcut_moe` async CPU/GPU overlap (`~85–93%` of CPU latency hidden behind GDP/DSA +
`shared_experts`), EXL3 `7/6-bpw` trunk with `cubit` SM120 direct SASS `L2::evict_first` cubins
(`regcount=64`, 4 CTA/SM), zero-VRAM UVA `tok_embeddings`, and 4-bit L=12 `trellis-kv` (`264 B/tok`)
supporting **`530K` context 100% in VRAM** or **native `1M` (`1,088,032` tok) in Cold-RAM UVA**.

- **Measured record (`1× RTX 5090`, WITH Pixtral Vision + `MTP k=2`, `0` Xids):**
  - **Speed champion (`PROFILE=speed`, `SLOTS=246`, FP8 `208K` KV):** **`331.9 tok/s`** `math_step`
    (`317.3` med), **`271.5`** `code_fib`, **`270.5`** `prime_check`, **`260.7`** Fraser greedy,
    **`237.2`** Fraser sampled at `600 W` (clock offsets `+300/+6000`); **`304.7 tok/s`** at the `400 W` cap;
    **`294.9 tok/s`** on 14-thread consumer Ryzen 9 9950X simulation (`400 W` cap).
  - **512K in-VRAM champion (`PROFILE=vram512k`, `SLOTS=232`, `530,650` GPU KV):** **`307.4 tok/s`**
    (`600 W`) / `274.4` (`400 W` cap), **4/4 NIAH PASS** (`32K / 131K / 262K / 490K` @ `3.7–4.5K tok/s`),
    **GSM8K-100 `99/100` (`99.0%`)**, `KL = 0.00837` vs official BF16, Vision OCR PASS, Tools PASS.
  - **1M Cold-RAM UVA champion (`PROFILE=1m`, `SLOTS=232`, `1,088,032` KV, `1.40 GiB` VRAM + `2.71 GiB` RAM):**
    **`301.1 tok/s`** (`600 W`), **2/2 NIAH PASS (`500K` & `999,913` ~1M tok @ `2,268 tok/s`)**.
- **Deep dive:** [`docs/benchmarks/nemochonk-nano-95b-1x5090-2026-12-18.md`](../docs/benchmarks/nemochonk-nano-95b-1x5090-2026-12-18.md).

## 1. Pre-Flight Check

```bash
# 1 free RTX 5090 (32 GB, sm_120)
nvidia-smi --query-gpu=index,name,memory.total,memory.used,power.limit --format=csv
# Host CPU: AVX-512 VNNI (AMD Zen 4/5 Ryzen 7950X/9950X/Threadripper PRO or Intel Sapphire/Emerald Rapids)
grep -m1 -o 'avx512vnni' /proc/cpuinfo
# Host RAM: >= 64 GiB (~48-52 GiB used); Free disk: >= 120 GB
free -g && df -h /srv
```

## 2. Get the Image

Primary (unified pre-built GHCR image shared across `1×`, `2×`, and `4× RTX 5090` — includes all
SM120 CUDA extensions, `trellis_kv_smqa`, `libnano_tier.so`, and all 8 `cubit` SASS cubins):

```bash
export IMAGE=ghcr.io/kacper-daftcode/vllm-moet:nemochonk-nano-r5
docker pull "$IMAGE"
```

Fallback (build locally from source; requires `vllm-moet-sm120:nemochonk-nano-r4` base):

```bash
export IMAGE=vllm-moet-sm120:nemochonk-nano-r5
DOCKER_BUILDKIT=1 docker build -f Dockerfile.sm120-nemochonk-1gpu -t "$IMAGE" .
```

## 3. Prepare Model, EXL3 7/6-bpw Pack & MXFP4 Expert Store

```bash
export MODEL_DIR=/srv/models/NemoChonk-Nano-95B-A7B-Preview
export EXL3_DIR=/srv/models/NemoChonk-Nano-95B-A7B-EXL3-Trunk-d7v6
export STORE_DIR=/srv/nemochonk-nano-1gpu/store
hf download mistralai/NemoChonk-Nano-95B-A7B-Preview --local-dir "$MODEL_DIR"
hf download thepiratelab/NemoChonk-Nano-95B-A7B-EXL3-Trunk-d7v6 --local-dir "$EXL3_DIR"
python3 tools/nemochonk_sm120/nano_1gpu/build_nano_store.py --model-dir "$MODEL_DIR" --store-dir "$STORE_DIR"
```

- `EXL3_DIR` holds the `4.39 GiB` Hessian-calibrated EXL3 MUL1 `K=7` trunk + `K=6` Vision/`lm_head`/MTP sidecar pack (shared identically between `1× 5090` Hybrid and `2× 5090` Turbo).
- `STORE_DIR` holds `layer00.bin..layer28.bin` (`46.22 GiB` contiguous native MXFP4 expert records, built locally in ~14 s from the official safetensors).

## 4. Launch

Choose one of the 3 certified profiles (`vram512k`, `speed`, or `1m`):

```bash
# Profile A (Default) — 530K context 100% in GPU VRAM (trellis-kv, SLOTS=232, MTP k=2, Pixtral Vision):
GPU=0 PROFILE=vram512k MODEL_DIR="$MODEL_DIR" EXL3_DIR="$EXL3_DIR" STORE_DIR="$STORE_DIR" \
  docker/sm120/run-nemochonk-nano-1gpu.sh

# Profile B — Peak Decode Speed (SLOTS=246, 208K FP8 VRAM KV, 332 tok/s @ 600W / 305 tok/s @ 400W cap):
GPU=0 PROFILE=speed MODEL_DIR="$MODEL_DIR" EXL3_DIR="$EXL3_DIR" STORE_DIR="$STORE_DIR" \
  docker/sm120/run-nemochonk-nano-1gpu.sh

# Profile C — Native 1M Context (1,088,032 tok Cold-RAM UVA, 1.40 GiB VRAM + 2.71 GiB RAM, 1M NIAH PASS):
GPU=0 PROFILE=1m MODEL_DIR="$MODEL_DIR" EXL3_DIR="$EXL3_DIR" STORE_DIR="$STORE_DIR" \
  docker/sm120/run-nemochonk-nano-1gpu.sh
```

On 16-core consumer CPUs (e.g. Ryzen 9 9950X), the launcher automatically pins `DISPATCHER_CPU=1`
and `POOL_CPUS=2..15` (14 AVX-512 VNNI workers, certified at `294.9 tok/s` @ the 400 W cap).

## 5. Post-Deploy Verification Gate

```bash
curl -sf http://127.0.0.1:8022/v1/models | jq .
docker logs nemochonk-nano-1gpu 2>&1 | grep -E "Model loading|GPU KV cache size|SPARSE_MQA|NanoHybrid" | tail -n 15
```

Expected: `Model loading took 26.55–27.77 GiB`, `GPU KV cache size: 530,650` (`vram512k`) / `208,523` (`speed`) / `1,088,032` (`1m`), `[NanoHybrid] CPU tier dispatcher + ... workers STARTED`, `0` Xids.

## 6. Known Gotchas

- **Requires `--ulimit memlock=-1:-1`** (already set by the launcher) so `cudaHostRegisterMapped` can pin the UVA `tok_embeddings` (`1.50 GiB`) and optional Cold-RAM `trellis-kv` slab (`2.71 GiB`).
- **Keep `VLLM_MOET_VMM_COMPRESS=0`**: PyTorch `expandable_segments` can leave a sticky `cudaErrorMemoryAllocation` when VRAM headroom is tight near `31.2 GiB`.
- **Single-user / low concurrency (`MAX_NUM_SEQS=2`)**: CPU AVX-512 VNNI miss execution scales linearly with unique cold experts per step; `C=1..2` keeps `gpu_wait_us = 5–24 µs` via `shortcut_moe`.
