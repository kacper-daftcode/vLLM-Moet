---
id: glm54-nvfp4-8xpro6000
model: Inferact/GLM-5.4-NVFP4
hardware: 8x RTX PRO 6000 Blackwell (96 GB, sm_120)
ghcr_image: ghcr.io/kacper-daftcode/vllm-moet:glm54-nvfp4-r3
local_tag: vllm-moet-sm120:glm54-nvfp4-r3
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
slots**) with **1,076,302 pure-VRAM KV tokens (full 1M context, zero CPU offload)**, end-to-end
FP16 NVFP4 Dual-Bank MLA (`8.67 us`), **Fused `HRing + ResidualAdd + RMSNorm`** (`11.08 us` live
@ `T=4`, 0 separate `fused_add_rms_norm` calls across all 106 layers, 0 `CCTL.IVALL`, plus 4/step
DFlash2 aux-tap AllReduce dedup), Zero-Copy Hybrid `B12X+CUTLASS` MoE (`T<=512` decode / `T>512`
prefill), Early-PDL Fused MoE Router (`4.82 us`), online FP8 DFlash2 + `lm_head`, side-stream
`_mxfp8_prologue`, `sasskit l2ef` binary-patched `mxfp8_gemm_cutlass_sm120.so`, `IDX_SPLIT` 21/21
+ `glm54_radix_topk2048_sm120`, and `TQ_FAIR` SRPT scheduling.

- **Measured record (8× RTX PRO 6000, DFlash2 `K=3`, M8 Fused HRingNorm):** `18.62 ms/step`
  (`110.9 tok/s` prose / `150.0` 9K coding; `171.4 tok/s` 9K coding with `K=7`), `27.77 ms/step`
  (`305.4 tok/s`) @ `C=4`, `37.91 ms/step` (`422.1 tok/s` decode) @ `C=8`, `49.28 ms/step`
  (`652.6` decode / `747.1` coding) @ `C=16`, **`68.01 ms/step` (`946.8 tok/s` decode — `3.13×`
  vs Baseline-1; `1,010.2 tok/s` 9K multi-session coding with `74.1 ms` ITL p95)** @ `C=32`, cold
  prefill **`5,807 tok/s` (32K) / `5,781 tok/s` (131K) / `5,606 tok/s` (262K — `1.99×` vs
  Baseline-1)**, fairness **`0.12 s` new-request TTFT (`324×` vs Baseline-1)** with **`49.3
  tok/s/sess`** active decoders during 131K prefill, and **live 984,102-token (~1M) pure-VRAM 3/3
  needle retrieval at `4,625 tok/s`**.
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

Primary (pre-built self-contained GHCR image with all 4 SM120 `.so` kernels, 33 patches across
M1–M9 including fused `HRing + ResidualAdd + RMSNorm` and Re-entrant Loop-PP2 `cut=42`, and
Gate-3-certified `sasskit l2ef` `mxfp8_gemm_cutlass_sm120.so` baked in):

```bash
export IMAGE=ghcr.io/kacper-daftcode/vllm-moet:glm54-nvfp4-r3
docker pull "$IMAGE"
```

Fallback (build locally from source):

```bash
export IMAGE=vllm-moet-sm120:glm54-nvfp4-r3
DOCKER_BUILDKIT=1 docker build -f Dockerfile.sm120-glm54 --build-arg BUILD_FD=0 --build-arg REQUIRE_GLM54_KERNELS=1 -t "$IMAGE" .
```

## 3. Download the Models

```bash
export MODEL_DIR=/srv/models/GLM-5.4-NVFP4
export DRAFT_DIR=/srv/models/GLM-5.4-DFlash2
hf download Inferact/GLM-5.4-NVFP4 --local-dir "$MODEL_DIR"
hf download Inferact/GLM-5.4-DFlash2 --local-dir "$DRAFT_DIR"
```

## 4. Launch (8× RTX PRO 6000)

**Mode A — `TP=8` (peak decode latency & throughput: `18.62 ms/step`, `947–1,010 tok/s`, `1.08M` pure-VRAM KV):**

```bash
GPUS=0,1,2,3,4,5,6,7 PORT=8000 MODE=tp8 WEIGHT_FORMAT=nvfp4 KV_DTYPE=nvfp4_ds_mla \
  SPEC=dflash2 DFLASH_MODEL="$DRAFT_DIR" DFLASH_K=3 KV_OFFLOAD_GB=0 \
  GPU_UTIL=0.99 MAX_MODEL_LEN=1048576 IMAGE="$IMAGE" MODEL_DIR="$MODEL_DIR" \
  docker/sm120/run-glm54-sm120.sh
```

*(Pass `DFLASH_K=7` instead of `3` for peak single-stream 9K coding throughput `171.4 tok/s`.)*

**Mode B — Re-entrant Loop-PP2 (`cut=42`, `TP=4` intra-NUMA × `PP=2`: `2.11M` pure-VRAM KV / 2× concurrent >1M contexts + `6,540 tok/s` peak prefill, 0 duplicated layers):**

```bash
GPUS=0,1,2,3,4,5,6,7 PORT=8000 MODE=pp2_reent WEIGHT_FORMAT=nvfp4 KV_DTYPE=nvfp4_ds_mla \
  SPEC=dflash2 DFLASH_MODEL="$DRAFT_DIR" DFLASH_K=3 KV_OFFLOAD_GB=0 \
  GPU_UTIL=0.965 MAX_MODEL_LEN=1048576 IMAGE="$IMAGE" MODEL_DIR="$MODEL_DIR" \
  docker/sm120/run-glm54-sm120.sh
```

## 5. Post-Deploy Verification Gate

```bash
docker logs glm54-sm120-tp8 2>&1 | grep -E "SM120_PCIE_IPC|fused router|B12xExperts|GPU KV cache size" | tail -n 15
curl -sf http://127.0.0.1:8000/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "glm-5.4",
  "messages": [{"role": "user", "content": "What is the sum of all prime numbers strictly less than 100?"}],
  "max_tokens": 256, "temperature": 0, "chat_template_kwargs": {"reasoning_effort": "low"}
}' | python3 -c "import sys,json; r=json.load(sys.stdin); print(r['usage'], r['choices'][0]['message']['content'])"
```

Expected: `GPU KV cache size: ~1,076,302 tokens` (`1.03× @ 1,048,576`), `1060` prime-sum answer,
`~18.6 ms/step` single-stream, `~68.0 ms/step` (`947 tok/s`) at 32 streams.

## 6. Known Gotchas

- Never set `NCCL_P2P_READ_ENABLE=1` on PCIe Gen5 SM120 hosts: posted PCIe5 writes (`NCCL_P2P_LEVEL=SYS`,
  `NCCL_NVLS_ENABLE=0`, `NCCL_NTHREADS=640`) deliver `48 GB/s` Ring BusBW (`1.43×–1.78×` faster than P2P reads),
  while `HRing-Free/1Ap` handles all `T <= 256` decode AllReduces at `14.4–147.4 us`.
- Always keep `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=128`, `VLLM_TQ_INDEXER_PREFILL_FACTOR=1`, and
  `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` for OOM-free 1M pure-VRAM prefill.
- Always use `docker stop -t 60` (never `docker kill` on a busy GPU container).
