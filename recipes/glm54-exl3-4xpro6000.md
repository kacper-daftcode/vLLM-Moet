---
id: glm54-exl3-4xpro6000
model: thepiratelab/GLM-5.4-EXL3-3.08bpw
hardware: 4x RTX PRO 6000 Blackwell (96 GB, sm_120)
ghcr_image: ghcr.io/kacper-daftcode/vllm-moet:glm54-exl3-r1
local_tag: vllm-moet-sm120:glm54-exl3-r1
dockerfile: Dockerfile.sm120-glm54
launcher: docker/sm120/run-glm54-sm120.sh
hf_models:
  - thepiratelab/GLM-5.4-EXL3-3.08bpw
  - Inferact/GLM-5.4-DFlash2
blog_url: https://thepiratelab.com/recipes/glm54-exl3-4xpro6000
---

# Recipe: GLM-5.4 (753B / 106-slot Looped MoE, EXL3 `3.08 bpw` + Vision) on 4× RTX PRO 6000

Fits the full 753B / 106-slot looped **GLM-5.4** (`GlmLoopForConditionalGeneration`, including the
lossless BF16 24-block Vision tower) onto just **four** 96 GB RTX PRO 6000 cards (`MODE=dp2_tp4`,
`TP=4`, `PP=1`, `DCP=1`, `77.8 GiB/GPU` text-only / `78.2 GiB/GPU` with Vision) with **`334,753`
pure-VRAM KV tokens** (`211,059` with full video+image Vision cache, or `~320K+` with image-only
Vision).

Uses loop-aware dual-cycle-calibrated pure-integer per-expert mixed EXL3 MUL1 (`3.08 bpw`: `17,664`
experts at `K=3` + `1,536` highest dual-cycle-sensitivity experts at `K=4`, `L77 SQNR = 41.17 dB`)
paired with byte-identical MXFP8 non-routed weights and lossless BF16 Vision (`base/`), zero-duplication
`Exl3LoopTier` inside 128 MiB `Exl3Arena` slabs, `m8w`/`x4cf` SM120 direct-SASS cubins
(`VLLM_TQ_EXL3_MIXED_WIDE_PAR=1`, `VLLM_MOET_VMM_COMPRESS=1`), Fused `HRing + ResidualAdd + RMSNorm`
(`TP=4` intra-NUMA), Early-PDL Fused MoE Router, online FP8 DFlash2 (`K=3`) + `lm_head`, and
`sasskit l2ef` MXFP8.

- **Measured record (`4× PRO 6000`, `MODE=dp2_tp4`, DFlash2 `K=3`):** **`92.6–117.8 tok/s`**
  (`22.5 ms/step`, `24.9 ms` ITL p95) @ `C=1`, `170.7 tok/s` @ `C=4`, `214–240 tok/s` @ `C=8`,
  `300–334 tok/s` @ `C=16`, **`392–436 tok/s`** (`727 tok/s` EN prose) @ `C=32`, **`2,737 tok/s`**
  cold prefill (`32K`), **`334,753` pure-VRAM KV tokens** (`262K` context).
- **Live Vision certification (4× PRO 6000, lossless BF16 `visual.blocks.[0-23]`):** `2/2` live image
  requests PASS (shape/color/position `0.61 s`, OCR math `"42 + 17 = ?" → 59` in `0.39 s`).
- **8-card companion recipe:** [`recipes/glm54-exl3-8xpro6000.md`](glm54-exl3-8xpro6000.md)
  (`DP2 × TP4` `865 tok/s` @ `C=64` & `M9 Re-entrant PP2 cut=42` `3.08M` pure-VRAM KV).
- **Deep dive:** [`docs/glm54-sm120.md`](../docs/glm54-sm120.md),
  [`docs/benchmarks/glm54-exl3-sm120-2026-12-26.md`](../docs/benchmarks/glm54-exl3-sm120-2026-12-26.md).

## 1. Pre-Flight Check

```bash
# 4 free RTX PRO 6000 (96 GB each; launcher refuses busy GPUs > 1024 MiB)
nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv
nvidia-smi topo -p2p r
# Host RAM: >= 64 GiB (pure VRAM) or >= 256 GiB (with CPU KV offload) | Disk: >= 340 GB free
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

## 4. Launch (4× RTX PRO 6000)

```bash
GPUS=0,1,2,3 PORT=8000 MODE=dp2_tp4 WEIGHT_FORMAT=exl3_mixed KV_DTYPE=nvfp4_ds_mla \
  SPEC=dflash2 DFLASH_MODEL=/dflash2 DFLASH_K=3 MAX_SEQS=32 WIDE_MAX_ROWS=256 \
  GPU_UTIL=0.97 MAX_MODEL_LEN=294912 KV_OFFLOAD_GB=0 IDX_FACTOR=1 VMM_COMPRESS=1 \
  IMAGE="$IMAGE" MODEL_DIR="$MODEL_DIR" \
  EXTRA_DOCKER_ARGS="-v ${DRAFT_DIR}:/dflash2:ro" \
  EXTRA_ARGS="--language-model-only" \
  docker/sm120/run-glm54-sm120.sh
```

*(Drop `--language-model-only` to enable lossless BF16 Vision; pass `--limit-mm-per-prompt '{"video":0}'`
for image-only Vision to maximize pure-VRAM KV capacity.)*

## 5. Post-Deploy Verification Gate

```bash
docker logs glm54-sm120-dp4c 2>&1 | grep -E "SM120_PCIE_IPC|fused router|_BoundExl3MoE|GPU KV cache size" | tail -n 15
curl -sf http://127.0.0.1:8000/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "glm-5.4",
  "messages": [{"role": "user", "content": "What is the sum of all prime numbers strictly less than 100?"}],
  "max_tokens": 256, "temperature": 0, "chat_template_kwargs": {"reasoning_effort": "low"}
}' | python3 -c "import sys,json; r=json.load(sys.stdin); print(r['usage'], r['choices'][0]['message']['content'])"
```

Expected: `Model loading took ~77.79 GiB` (text-only) / `~78.16 GiB` (with Vision),
`GPU KV cache size: ~334,753 tokens` (`1.14× @ 294,912`), exact `1060` prime-sum answer.

## 6. Known Gotchas

- Never set `NCCL_P2P_READ_ENABLE=1` on PCIe Gen5 SM120 hosts; keep posted PCIe5 writes and intra-NUMA `HRingNorm`.
- Keep `MAX_SEQS * (1 + DFLASH_K) * 2 <= WIDE_MAX_ROWS` (`32 * 4 * 2 = 256` at `K=3`).
- Always use `docker stop -t 60` (never `docker kill` on a busy GPU container).
