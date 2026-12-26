---
id: glm54-exl3-8xpro6000
model: thepiratelab/GLM-5.4-EXL3-3.08bpw
hardware: 8x RTX PRO 6000 Blackwell (96 GB, sm_120)
ghcr_image: ghcr.io/kacper-daftcode/vllm-moet:glm54-exl3-r1
local_tag: vllm-moet-sm120:glm54-exl3-r1
dockerfile: Dockerfile.sm120-glm54
launcher: docker/sm120/run-glm54-sm120.sh
hf_models:
  - thepiratelab/GLM-5.4-EXL3-3.08bpw
  - Inferact/GLM-5.4-DFlash2
blog_url: https://thepiratelab.com/recipes/glm54-exl3-8xpro6000
---

# Recipe: GLM-5.4 (753B / 106-slot Looped MoE, EXL3 `3.08 bpw` + Vision) on 8× RTX PRO 6000

Serves the unified [`thepiratelab/GLM-5.4-EXL3-3.08bpw`](https://huggingface.co/thepiratelab/GLM-5.4-EXL3-3.08bpw)
Hybrid MXFP8 + EXL3 MUL1 pack (`291.3 GiB`, including the lossless BF16 24-block Vision tower) across
**8× RTX PRO 6000 Blackwell (96 GB)** in two zero-cross-NUMA topologies:

- **Mode A — M9 Re-entrant Loop-PP2 (`cut=42`, `TP=4` intra-NUMA × `PP=2`, 0 duplicated physical layers):**
  Stage 0 (`L0..41`, `39.07 GiB/GPU`) and Stage 1 (`L42..77` + DFlash2, `40.24 GiB/GPU`) unlock
  **`3,080,674` pure-VRAM KV tokens (`2.94×` concurrent 1M contexts, zero CPU offload)** — `+46.1%`
  more pure-VRAM KV than NVFP4 M9 PP2 while running `+5%..+27%` faster at every decode and coding
  concurrency (`101.6–122.1 tok/s` / `19.9 ms/step` @ `C=1`, `513–585 tok/s` @ `C=32`, `4,193 tok/s`
  cold prefill).
- **Mode B — Dual 4-Card Replicas (`DP2 × TP4`, NUMA 0 port `8000` + NUMA 1 port `8001`):**
  Two isolated `--ipc=private` 4-card replicas with exact **`2.00×` linear NUMA scaling** and zero
  cross-NUMA traffic: **`177–231 tok/s`** @ `C=2`, **`787–865 tok/s`** @ `C=64` (up to `~1,454 tok/s`
  on EN prose), **`5,467 tok/s`** aggregate cold prefill (`2×32K`), **`669,506` pure-VRAM KV tokens**
  (`12/12` Quality Parity across both replicas).
- **Deep dive:** [`docs/glm54-sm120.md`](../docs/glm54-sm120.md),
  [`docs/benchmarks/glm54-exl3-sm120-2026-12-26.md`](../docs/benchmarks/glm54-exl3-sm120-2026-12-26.md).

## 1. Pre-Flight Check

```bash
# 8 free RTX PRO 6000 (96 GB each; launcher refuses busy GPUs > 1024 MiB)
nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv
nvidia-smi topo -p2p r
# Host RAM: >= 128 GiB | Disk: >= 340 GB free
free -g && df -h /srv
```

## 2. Get the Image

```bash
export IMAGE=ghcr.io/kacper-daftcode/vllm-moet:glm54-exl3-r1
docker pull "$IMAGE"
```

## 3. Download the Models

```bash
export MODEL_DIR=/srv/models/GLM-5.4-EXL3-3.08bpw
export DRAFT_DIR=/srv/models/GLM-5.4-DFlash2
hf download thepiratelab/GLM-5.4-EXL3-3.08bpw --local-dir "$MODEL_DIR"
hf download Inferact/GLM-5.4-DFlash2 --local-dir "$DRAFT_DIR"
```

## 4. Launch (8× RTX PRO 6000)

**Mode A — M9 Re-entrant Loop-PP2 (`cut=42`: `3,080,674` pure-VRAM KV tokens, `19.9 ms/step` C=1):**

```bash
GPUS=0,1,2,3,4,5,6,7 PORT=8000 MODE=pp2_reent PP2_CUT=42 WEIGHT_FORMAT=exl3_mixed \
  KV_DTYPE=nvfp4_ds_mla SPEC=dflash2 DFLASH_MODEL=/dflash2 DFLASH_K=3 MAX_SEQS=32 \
  GPU_UTIL=0.965 MAX_MODEL_LEN=1048576 KV_OFFLOAD_GB=0 IDX_FACTOR=1 VMM_COMPRESS=1 \
  IMAGE="$IMAGE" MODEL_DIR="$MODEL_DIR" \
  EXTRA_DOCKER_ARGS="-v ${DRAFT_DIR}:/dflash2:ro" \
  EXTRA_ARGS="--language-model-only" \
  docker/sm120/run-glm54-sm120.sh
```

**Mode B — Dual 4-Card Replicas (`DP2 × TP4`, zero cross-NUMA traffic: `865 tok/s` @ 64 streams, `5.47K` prefill):**

```bash
# Replica 0 (NUMA 0, port 8000)
GPUS=0,1,2,3 NAME=glm54-exl3-n0 PORT=8000 CPUS=0-63,128-191 CPUSET_MEMS=0 \
  CACHE_DIR=/srv/cache-exl3-n0 MODE=dp2_tp4 WEIGHT_FORMAT=exl3_mixed KV_DTYPE=nvfp4_ds_mla \
  SPEC=dflash2 DFLASH_MODEL=/dflash2 DFLASH_K=3 MAX_SEQS=32 WIDE_MAX_ROWS=256 \
  GPU_UTIL=0.97 MAX_MODEL_LEN=294912 KV_OFFLOAD_GB=0 IDX_FACTOR=1 VMM_COMPRESS=1 \
  IMAGE="$IMAGE" MODEL_DIR="$MODEL_DIR" \
  EXTRA_DOCKER_ARGS="-v ${DRAFT_DIR}:/dflash2:ro" \
  EXTRA_ARGS="--language-model-only" \
  docker/sm120/run-glm54-sm120.sh

# Replica 1 (NUMA 1, port 8001)
GPUS=4,5,6,7 NAME=glm54-exl3-n1 PORT=8001 CPUS=64-127,192-255 CPUSET_MEMS=1 \
  CACHE_DIR=/srv/cache-exl3-n1 MODE=dp2_tp4 WEIGHT_FORMAT=exl3_mixed KV_DTYPE=nvfp4_ds_mla \
  SPEC=dflash2 DFLASH_MODEL=/dflash2 DFLASH_K=3 MAX_SEQS=32 WIDE_MAX_ROWS=256 \
  GPU_UTIL=0.97 MAX_MODEL_LEN=294912 KV_OFFLOAD_GB=0 IDX_FACTOR=1 VMM_COMPRESS=1 \
  IMAGE="$IMAGE" MODEL_DIR="$MODEL_DIR" \
  EXTRA_DOCKER_ARGS="-v ${DRAFT_DIR}:/dflash2:ro" \
  EXTRA_ARGS="--language-model-only" \
  docker/sm120/run-glm54-sm120.sh
```

*(Omit `--language-model-only` to enable lossless BF16 Vision; pass `--limit-mm-per-prompt '{"video":0}'` for image-only Vision.)*

## 5. Post-Deploy Verification Gate

```bash
docker logs glm54-sm120-pp2-reent 2>&1 | grep -E "Model loading took|GPU KV cache size|SM120_PCIE_IPC|fused router" | tail -n 15
curl -sf http://127.0.0.1:8000/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "glm-5.4",
  "messages": [{"role": "user", "content": "What is the sum of all prime numbers strictly less than 100?"}],
  "max_tokens": 256, "temperature": 0, "chat_template_kwargs": {"reasoning_effort": "low"}
}' | python3 -c "import sys,json; r=json.load(sys.stdin); print(r['usage'], r['choices'][0]['message']['content'])"
```

Expected (Mode A `pp2_reent`): `Model loading took ~39.07 GiB` (S0) / `~40.24 GiB` (S1),
`GPU KV cache size: ~3,080,674 tokens` (`2.94× @ 1,048,576`), exact `1060` prime-sum answer.

## 6. Known Gotchas

- Never set `NCCL_P2P_READ_ENABLE=1` on PCIe Gen5 SM120 hosts; keep posted PCIe5 writes and intra-NUMA `HRingNorm`.
- In `DP2 × TP4`, assign distinct `CACHE_DIR`, `NAME`, `PORT`, `CPUS`, and `CPUSET_MEMS` per replica (`IPC=private` is default in `MODE=dp2_tp4`).
- Always use `docker stop -t 60` (never `docker kill` on a busy GPU container).
