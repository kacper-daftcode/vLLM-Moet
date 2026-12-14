---
id: deepseek-v41-hybrid-5090
model: deepseek-ai/DeepSeek-V4.1-Flash-1214
hardware: 1-4x RTX 5090 (32 GB) or 1-2x RTX PRO 6000 (96 GB)
ghcr_image: ghcr.io/kacper-daftcode/vllm-moet:dsv41-hybrid-znver4-r39
local_tag: vllm-moet-sm120:dsv41-nightly-df3bd094-r39-hyb-engram
dockerfile: Dockerfile.sm120-dsv41-nightly
launcher: docker/sm120/run-dsv41-5090.sh
hf_models:
  - deepseek-ai/DeepSeek-V4.1-Flash-1214
blog_url: https://thepiratelab.com/recipes/deepseek-v41-hybrid-5090
---

# Recipe: DeepSeek-V4.1-Flash-1214 (MoET Hybrid) on 1–4× RTX 5090 / 1–2× PRO 6000

Runs the official full-precision `DeepSeek-V4.1-Flash-1214` checkpoint (identical 96,085-key weight
layout and config as `-1017`) on 32–192 GB total VRAM by keeping dense weights, KV cache, and
hot/LRU experts on GPU while computing every missed routed expert on CPU (AVX-512 MXFP4) inside
the captured CUDA graph — **bit-identical** to the all-resident GPU path. Supports 512 / 384 / 256 /
128 GB host RAM tiers via `io_uring` NVMe streaming for Engram and cold experts.

- **Measured record (4× RTX 5090, measured on `-1017`):** `147 tok/s` short, `94 tok/s` BRRR,
  `84–86.5 tok/s` 30-min mixed soak, `4.7K` prefill, `512K` context, 0 bit mismatches.
- **Deep dive:** [`docs/moet-hybrid.md`](../docs/moet-hybrid.md),
  [`docs/benchmarks/moet-hybrid-4x5090-2026-11-04.md`](../docs/benchmarks/moet-hybrid-4x5090-2026-11-04.md).

## 1. Pre-Flight Check

```bash
python3 tools/moet_preflight.py deepseek-v41-hybrid-5090 --disk-path /srv
nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv
# Consumer RTX 5090 requires PCIe P2P enabled (if you see CNS/NS, apply https://github.com/kacper-daftcode/rtx-p2p first):
nvidia-smi topo -p2p r
# CPU MUST support AVX-512 BF16 + VNNI + VBMI:
grep -m1 -oE "avx512(bf16|vnni|vbmi)" /proc/cpuinfo | sort -u
# Check host RAM (determines preset: 512 / 384 / 256 / 128 GB) and NVMe free space (>= 900 GB):
free -g && df -h /srv
```

## 2. Get the Image

Primary (pre-built GHCR image on `-r39` with CPU tier + Engram v2 compiled for `znver4` AVX-512):

```bash
export IMAGE=ghcr.io/kacper-daftcode/vllm-moet:dsv41-hybrid-znver4-r39
docker pull "$IMAGE"
```

Optional local rebuild tuned to your exact CPU microarchitecture (`znver4` | `znver5` | `sapphirerapids`):

```bash
export IMAGE=vllm-moet-sm120:dsv41-nightly-df3bd094-r39-hyb-engram
DOCKER_BUILDKIT=1 docker build -f Dockerfile.sm120-dsv41-nightly \
  --build-arg VLLM_MOET_CPU_TIER_PATCH=1 \
  --build-arg VLLM_MOET_ENGRAM_V2_PATCH=1 \
  --build-arg VLLM_MOET_CPU_TIER_ARCH=znver4 \
  -t "$IMAGE" .
```

## 3. Download Model & Build One-Time Expert Store + Kernel Tables

```bash
export MODEL_DIR=/srv/models/DeepSeek-V4.1-Flash-1214
export STORE=/srv/packs/dsv41-hybrid
export CACHE_DIR=/srv/cache/ds41-hyb
export CPU_TIER_TABLES="$CACHE_DIR/cpu-tier-tables"

hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 --local-dir "$MODEL_DIR"

# Pack expert store on fast NVMe (269 GB, ~1 min):
DSV41_MODEL_DIR="$MODEL_DIR" python3 tools/dsv41_5090/cpu_moe/build_store.py --out "$STORE" --check 8

# Probe SM120 QMMA & b12x layout tables once per GPU model:
mkdir -p "$CPU_TIER_TABLES"
nvcc -O3 -std=c++17 -gencode arch=compute_120a,code=sm_120a \
  -o tools/dsv41_5090/cpu_moe/qmma_probe tools/dsv41_5090/cpu_moe/qmma_probe.cu
tools/dsv41_5090/cpu_moe/qmma_probe --tables "$CPU_TIER_TABLES"
python3 tools/dsv41_5090/cpu_tier/b12x_layout_probe.py --out "$CPU_TIER_TABLES"
```

## 4. Launch (Pick Your Hardware & RAM Tier)

```bash
# 4x RTX 5090 + 512 GB RAM (everything in RAM, 512K context):
docker/sm120/run-dsv41-5090.sh

# 4x RTX 5090 + 384 GB RAM (Engram on NVMe + full LRU):
ENGRAM_MODE=nvme STORE_MODE=all RESIDENT=0 SPARE=110 docker/sm120/run-dsv41-5090.sh

# 4x RTX 5090 + 256 GB or 128 GB RAM (Engram + cold experts on NVMe):
ENGRAM_MODE=nvme STORE_DRAM_RECORDS=auto docker/sm120/run-dsv41-5090.sh

# 2x or 1x RTX 5090 (virtual ranks):
TP=2 ENGRAM_MODE=nvme STORE_DRAM_RECORDS=auto docker/sm120/run-dsv41-5090.sh
TP=1 ENGRAM_MODE=nvme STORE_DRAM_RECORDS=auto docker/sm120/run-dsv41-5090.sh
```

For 1–2× RTX PRO 6000 (96 GB), set `SPARE=160` (2 cards) or `SPARE=80` (1 card) — see
[`docs/moet-hybrid.md`](../docs/moet-hybrid.md) for the full 96 GB card presets.

## 5. Post-Deploy Verification Gate

```bash
python3 tools/moet_verify.py deepseek-v41-hybrid-5090 --url http://127.0.0.1:8041 --container ds41-hyb
docker logs ds41-hyb 2>&1 | grep -E "cpu_tier|engram_v2|GPU KV cache" | tail -n 20
curl -sf http://127.0.0.1:8041/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "deepseek-ai/DeepSeek-V4.1-Flash",
  "messages": [{"role": "user", "content": "def fib(n):"}],
  "max_tokens": 128, "temperature": 0, "chat_template_kwargs": {"thinking": false}
}' | python3 -c "import sys,json; r=json.load(sys.stdin); print(r['usage'])"
```

Expected on 4× RTX 5090 + 512 GB: ~125–147 tok/s short prompt, 0 mismatches, ~29 GB VRAM/card.

## 6. Known Gotchas

- `ENGRAM_MODE=nvme` uses `io_uring` via [`docker/sm120/seccomp-io_uring.json`](../docker/sm120/seccomp-io_uring.json)
  (automatically passed by the launcher).
- If your CPU is not a 4-CCD 8-core-per-CCD layout, set `VRANK_CPUS` and `VRANK_DISPATCHERS` (see
  `docker/sm120/run-dsv41-5090.sh` header).
- Host systemd helpers for GPU power cap and kernel-thread affinity live in
  [`docker/sm120/host/`](../docker/sm120/host/README.md).
