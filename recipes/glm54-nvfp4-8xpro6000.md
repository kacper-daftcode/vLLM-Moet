---
id: glm54-nvfp4-8xpro6000
model: Inferact/GLM-5.4-NVFP4
hardware: 8x RTX PRO 6000 Blackwell (96 GB, sm_120)
ghcr_image: ghcr.io/kacper-daftcode/vllm-moet:glm54-nvfp4-r1
local_tag: vllm-moet-sm120:glm54-nvfp4-r1
dockerfile: Dockerfile.sm120-glm54
launcher: docker/sm120/run-glm54-sm120.sh
hf_models:
  - Inferact/GLM-5.4-NVFP4
  - Inferact/GLM-5.4-DFlash2
blog_url: https://thepiratelab.com/recipes/glm54-nvfp4-8xpro6000
---

# Recipe: GLM-5.4 (753B / 106-slot Looped MoE, NVFP4 + DFlash2, 1M Pure VRAM) on 8× RTX PRO 6000

Full-speed 8-card PCIe Gen5 serving stack (`TP=8`, `PP=1`, `DCP=1`, `--language-model-only`) for
753B GLM-5.4 (`GlmLoopForConditionalGeneration`, 78 physical layers unrolled to **106 executed
slots**) with **1,051,100 pure-VRAM KV tokens (full 1M context, zero CPU offload)**, end-to-end
FP16 NVFP4 Dual-Bank MLA (`8.67 us`), Adaptive Single-Aperture Posted-Write `HRing-Free/1Ap` IPC
AllReduce (`14.4 us` @ `T=8`), Zero-Copy Hybrid `B12X+CUTLASS` MoE (`T<=512` decode / `T>512`
prefill), Early-PDL Fused MoE Router (`4.82 us`), online FP8 DFlash2 + `lm_head`, side-stream
`_mxfp8_prologue`, `sasskit l2ef` binary-patched `mxfp8_gemm_cutlass_sm120.so`, `IDX_SPLIT` 21/21
+ `glm54_radix_topk2048_sm120`, and `TQ_FAIR` SRPT scheduling.

- **Measured record (8× RTX PRO 6000, stock clocks/power, DFlash2 `K=3`):** `18.90 ms/step`
  (`104.2 tok/s` prose / `138.0` 9K coding; `171.4 tok/s` 9K coding with `K=7`), `28.10 ms/step`
  @ `C=4`, `38.57 ms/step` (`423.5 tok/s` decode / `509.4` coding) @ `C=8`, `49.42 ms/step`
  (`641.5` decode / `725.1` coding) @ `C=16`, **`69.50 ms/step` (`932.0 tok/s` decode — `3.06×`
  vs Baseline-1; `1,016.8 tok/s` 9K multi-session coding)** @ `C=32`, cold prefill **`5,751 tok/s`
  (32K) / `5,743 tok/s` (131K) / `5,566 tok/s` (262K — `1.97×` vs Baseline-1)**, fairness **`0.12 s`
  new-request TTFT (`324×` vs Baseline-1)** with **`49.0 tok/s/sess`** active decoders during 131K
  prefill, and **live 984,102-token (~1M) pure-VRAM 3/3 needle retrieval at `4,625 tok/s`**.
- **Deep dive:** [`docs/glm54-sm120.md`](../docs/glm54-sm120.md),
  [`docs/benchmarks/glm54-nvfp4-sm120-2026-12-25.md`](../docs/benchmarks/glm54-nvfp4-sm120-2026-12-25.md).

## 1. Pre-Flight Check

```bash
# 8 free RTX PRO 6000 (96 GB each; launcher refuses busy GPUs > 1024 MiB)
nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv
nvidia-smi topo -p2p r
# Host RAM: >= 128 GiB | Disk: >= 450 GB free for Inferact/GLM-5.4-NVFP4 + DFlash2
free -g && df -h /srv
```

## 2. Get the Image

Primary (pre-built self-contained GHCR image with all 4 SM120 `.so` kernels, 27 patches, and
Gate-3-certified `sasskit l2ef` `mxfp8_gemm_cutlass_sm120.so` baked in):

```bash
export IMAGE=ghcr.io/kacper-daftcode/vllm-moet:glm54-nvfp4-r1
docker pull "$IMAGE"
```

Fallback (build locally from source):

```bash
export IMAGE=vllm-moet-sm120:glm54-nvfp4-r1
DOCKER_BUILDKIT=1 docker build -f Dockerfile.sm120-glm54 --build-arg BUILD_FD=0 --build-arg REQUIRE_GLM54_KERNELS=1 -t "$IMAGE" .
```

## 3. Download the Models

```bash
export MODEL_DIR=/srv/models/GLM-5.4-NVFP4
export DRAFT_DIR=/srv/models/GLM-5.4-DFlash2
hf download Inferact/GLM-5.4-NVFP4 --local-dir "$MODEL_DIR"
hf download Inferact/GLM-5.4-DFlash2 --local-dir "$DRAFT_DIR"
```

## 4. Launch (8× RTX PRO 6000, Full 1M Pure VRAM, Zero-Copy Hybrid MoE)

```bash
GPUS=0,1,2,3,4,5,6,7 PORT=8000 MODE=tp8 WEIGHT_FORMAT=nvfp4 KV_DTYPE=nvfp4_ds_mla \
  SPEC=dflash2 DFLASH_MODEL="$DRAFT_DIR" DFLASH_K=3 KV_OFFLOAD_GB=0 \
  GPU_UTIL=0.99 MAX_MODEL_LEN=1048576 IMAGE="$IMAGE" MODEL_DIR="$MODEL_DIR" \
  docker/sm120/run-glm54-sm120.sh
```

*(Pass `DFLASH_K=7` instead of `3` for peak single-stream 9K coding throughput `171.4 tok/s`.)*

## 5. Post-Deploy Verification Gate

```bash
docker logs glm54-sm120-tp8 2>&1 | grep -E "SM120_PCIE_IPC|fused router|B12xExperts|GPU KV cache size" | tail -n 15
curl -sf http://127.0.0.1:8000/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "glm-5.4",
  "messages": [{"role": "user", "content": "What is the sum of all prime numbers strictly less than 100?"}],
  "max_tokens": 256, "temperature": 0, "chat_template_kwargs": {"reasoning_effort": "low"}
}' | python3 -c "import sys,json; r=json.load(sys.stdin); print(r['usage'], r['choices'][0]['message']['content'])"
```

Expected: `GPU KV cache size: ~1,051,100 tokens` (`1.00× @ 1,048,576`), `1060` prime-sum answer,
`~18.9 ms/step` single-stream, `~69.5 ms/step` (`932 tok/s`) at 32 streams.

## 6. Known Gotchas

- Never set `NCCL_P2P_READ_ENABLE=1` on PCIe Gen5 SM120 hosts: posted PCIe5 writes (`NCCL_P2P_LEVEL=SYS`,
  `NCCL_NVLS_ENABLE=0`, `NCCL_NTHREADS=640`) deliver `48 GB/s` Ring BusBW (`1.43×–1.78×` faster than P2P reads),
  while `HRing-Free/1Ap` handles all `T <= 256` decode AllReduces at `14.4–147.4 us`.
- Always keep `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=128`, `VLLM_TQ_INDEXER_PREFILL_FACTOR=1`, and
  `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` for OOM-free 1M pure-VRAM prefill.
- Always use `docker stop -t 60` (never `docker kill` on a busy GPU container).
