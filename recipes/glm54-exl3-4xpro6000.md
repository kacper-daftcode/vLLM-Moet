---
id: glm54-exl3-4xpro6000
model: thepiratelab/GLM-5.4-EXL3-3.08bpw
hardware: 4x or 8x RTX PRO 6000 Blackwell (96 GB, sm_120)
ghcr_image: ghcr.io/kacper-daftcode/vllm-moet:glm54-exl3-r1
local_tag: vllm-moet-sm120:glm54-exl3-r1
dockerfile: Dockerfile.sm120-glm54
launcher: docker/sm120/run-glm54-sm120.sh
hf_models:
  - thepiratelab/GLM-5.4-EXL3-3.08bpw
  - Inferact/GLM-5.4-DFlash2
blog_url: https://thepiratelab.com/recipes/glm54-exl3-4xpro6000
---

# Recipe: GLM-5.4 (753B / 106-slot Looped MoE, EXL3 `3.08 bpw` + Vision + DFlash2) on 4× or 8× RTX PRO 6000

Fits the full 753B / 106-slot looped **GLM-5.4** (`GlmLoopForConditionalGeneration`, including the
lossless BF16 24-block Vision tower) onto just **four** 96 GB RTX PRO 6000 cards (`MODE=dp2_tp4`,
`TP=4`, `PP=1`, `DCP=1`, `77.8 GiB/GPU` text-only / `78.2 GiB/GPU` with Vision), enabling **two
independent zero-cross-NUMA 4-card replicas (`DP2 × TP4`)** on an 8-card host — OR **3,080,674
pure-VRAM KV tokens (`2.94×` concurrent 1M contexts)** on 8 cards via **M9 Re-entrant Loop-PP2
(`cut=42`)**.

Uses loop-aware dual-cycle-calibrated pure-integer per-expert mixed EXL3 MUL1 (`3.08 bpw`: `17,664`
experts at `K=3` + `1,536` highest dual-cycle-sensitivity experts at `K=4`, `L77 SQNR = 41.17 dB`)
paired with byte-identical MXFP8 non-routed weights and lossless BF16 Vision (`base/`), zero-duplication
`Exl3LoopTier` inside 128 MiB `Exl3Arena` slabs, `m8w`/`x4cf` SM120 direct-SASS cubins
(`VLLM_TQ_EXL3_MIXED_WIDE_PAR=1`, `VLLM_MOET_VMM_COMPRESS=1`), Fused `HRing + ResidualAdd + RMSNorm`
(`TP=4` intra-NUMA), Early-PDL Fused MoE Router, online FP8 DFlash2 (`K=3`) + `lm_head`, and
`sasskit l2ef` MXFP8.

- **Measured record (`4× PRO 6000`, `MODE=dp2_tp4`, DFlash2 `K=3`):** `92.6–117.8 tok/s` (`22.5 ms/step`,
  `24.9 ms` ITL p95) @ `C=1`, `170.7 tok/s` @ `C=4`, `214–240 tok/s` @ `C=8`, `300–334 tok/s` @ `C=16`,
  `392–436 tok/s` (`727 tok/s` EN prose) @ `C=32`, `2.74K tok/s` cold prefill, **`334,753` pure-VRAM KV
  tokens** (`211,059` with lossless BF16 Vision enabled).
- **Measured record (`8× PRO 6000`, `DP2 × TP4`, NUMA 0+1):** exact `2.00×` scaling — **`177–231 tok/s`**
  @ `C=2`, **`787–865 tok/s`** @ `C=64`, **`5,467 tok/s`** cold prefill (`2×32K`), **`669,506` pure-VRAM KV**.
- **Measured record (`8× PRO 6000`, `MODE=pp2_reent`, M9 `cut=42`):** **`3,080,674` pure-VRAM KV tokens**
  (`2.94×` concurrent 1M contexts, zero CPU offload), **`101.6–122.1 tok/s` (`19.9 ms/step`)** @ `C=1`,
  **`513–585 tok/s`** @ `C=32` (`+5%..+27%` faster than NVFP4 M9 PP2), `4,193 tok/s` cold prefill.
- **Deep dive:** [`docs/glm54-sm120.md`](../docs/glm54-sm120.md),
  [`docs/benchmarks/glm54-exl3-sm120-2026-12-26.md`](../docs/benchmarks/glm54-exl3-sm120-2026-12-26.md).

## 1. Pre-Flight Check

```bash
# 4 free RTX PRO 6000 (or 8 for DP2xTP4 / M9 PP2; launcher refuses busy GPUs > 1024 MiB)
nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv
nvidia-smi topo -p2p r
# Host RAM: >= 64 GiB (pure VRAM) or >= 256 GiB (with CPU KV offload) | Disk: >= 320 GB free
free -g && df -h /srv
```

## 2. Get the Image

Primary (pre-built self-contained GHCR image with native `sm_120a` `flying-dutchman@50a93653`, 28
`cubit`-verified + `sasskit`-audited SM120 EXL3 SASS canons with fast TP4 `m8w`/`x4cf` routing, all
M1–M9 kernels & patches, and `sasskit l2ef` `mxfp8_gemm_cutlass_sm120.so` baked in):

```bash
export IMAGE=ghcr.io/kacper-daftcode/vllm-moet:glm54-exl3-r1
docker pull "$IMAGE"
```

Fallback (build locally from source):

```bash
export IMAGE=vllm-moet-sm120:glm54-exl3-r1
DOCKER_BUILDKIT=0 docker build -f Dockerfile.sm120-glm54 --build-arg BUILD_FD=1 --build-arg REQUIRE_GLM54_KERNELS=1 -t "$IMAGE" .
```

## 3. Download the Models

Single unified HuggingFace pack (`291.3 GiB`) holding `base/` (`30.54 GiB` MXFP8 + lossless BF16
Vision + tokenizer/config) and `exl3/` (`260.75 GiB`, 75 per-layer compacted `K3/K4` shards):

```bash
export MODEL_DIR=/srv/models/GLM-5.4-EXL3-3.08bpw
export DRAFT_DIR=/srv/models/GLM-5.4-DFlash2
hf download thepiratelab/GLM-5.4-EXL3-3.08bpw --local-dir "$MODEL_DIR"
hf download Inferact/GLM-5.4-DFlash2 --local-dir "$DRAFT_DIR"
```

## 4. Launch

**Mode A — Single 4-Card Replica (`MODE=dp2_tp4`: `335K` pure-VRAM KV text-only, or `211K–320K` with lossless BF16 Vision):**

```bash
GPUS=0,1,2,3 PORT=8000 MODE=dp2_tp4 WEIGHT_FORMAT=exl3_mixed KV_DTYPE=nvfp4_ds_mla \
  SPEC=dflash2 DFLASH_MODEL=/dflash2 DFLASH_K=3 MAX_SEQS=32 WIDE_MAX_ROWS=256 \
  GPU_UTIL=0.97 MAX_MODEL_LEN=294912 KV_OFFLOAD_GB=0 IDX_FACTOR=1 VMM_COMPRESS=1 \
  IMAGE="$IMAGE" MODEL_DIR="$MODEL_DIR" \
  EXTRA_DOCKER_ARGS="-v ${DRAFT_DIR}:/dflash2:ro" \
  EXTRA_ARGS="--language-model-only" \
  docker/sm120/run-glm54-sm120.sh
```

*(Drop `--language-model-only` to enable lossless BF16 Vision; add `--limit-mm-per-prompt '{"video":0}'`
for image-only Vision to maximize GPU KV capacity.)*

**Mode B — Dual 4-Card Replicas on 8× PRO 6000 (`DP2 × TP4`, zero cross-NUMA traffic: `787–865 tok/s` @ 64 streams, `5.47K` prefill):**

Launch Mode A on NUMA 0 (`GPUS=0,1,2,3 PORT=8000 NAME=glm54-exl3-n0 CPUS=0-63,128-191 CPUSET_MEMS=0`)
and a second isolated container on NUMA 1 (`GPUS=4,5,6,7 PORT=8001 NAME=glm54-exl3-n1 CPUS=64-127,192-255 CPUSET_MEMS=1`,
with separate `CACHE_DIR` per replica).

**Mode C — 8-Card M9 Re-entrant Loop-PP2 (`cut=42`: `3,080,674` pure-VRAM KV tokens = `2.94×` 1M contexts!):**

```bash
GPUS=0,1,2,3,4,5,6,7 PORT=8000 MODE=pp2_reent PP2_CUT=42 WEIGHT_FORMAT=exl3_mixed \
  KV_DTYPE=nvfp4_ds_mla SPEC=dflash2 DFLASH_MODEL=/dflash2 DFLASH_K=3 MAX_SEQS=32 \
  GPU_UTIL=0.965 MAX_MODEL_LEN=1048576 KV_OFFLOAD_GB=0 IDX_FACTOR=1 VMM_COMPRESS=1 \
  IMAGE="$IMAGE" MODEL_DIR="$MODEL_DIR" \
  EXTRA_DOCKER_ARGS="-v ${DRAFT_DIR}:/dflash2:ro" \
  EXTRA_ARGS="--language-model-only" \
  docker/sm120/run-glm54-sm120.sh
```

## 5. Post-Deploy Verification Gate

```bash
docker logs glm54-sm120-dp4c 2>&1 | grep -E "SM120_PCIE_IPC|fused router|_BoundExl3MoE|GPU KV cache size" | tail -n 15
curl -sf http://127.0.0.1:8000/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "glm-5.4",
  "messages": [{"role": "user", "content": "What is the sum of all prime numbers strictly less than 100?"}],
  "max_tokens": 256, "temperature": 0, "chat_template_kwargs": {"reasoning_effort": "low"}
}' | python3 -c "import sys,json; r=json.load(sys.stdin); print(r['usage'], r['choices'][0]['message']['content'])"
```

Expected: `Model loading took ~77.79 GiB` (4c) / `~39.07 & 40.24 GiB` (8c M9 PP2), `GPU KV cache size:
~334,753 tokens` (4c) / `~3,080,674 tokens` (8c M9 PP2), exact `1060` prime-sum answer.

## 6. Known Gotchas

- Never set `NCCL_P2P_READ_ENABLE=1` on PCIe Gen5 SM120 hosts; always use posted PCIe5 writes and
  intra-NUMA `HRingNorm` (`PCIE_IPC_AR=1`).
- Keep `MAX_SEQS * (1 + DFLASH_K) * 2 <= WIDE_MAX_ROWS` (`32 * 4 * 2 = 256` at `K=3`).
- Always use `docker stop -t 60` (never `docker kill` on a busy GPU container).
