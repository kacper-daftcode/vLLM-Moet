---
id: qwen38-flash-4xpro6000
model: Qwen/Qwen3.8-Flash-Next-FP8
hardware: 4x RTX PRO 6000 Blackwell (96 GB, sm_120)
ghcr_image: ghcr.io/kacper-daftcode/vllm-moet:qwen38-20073-r2
local_tag: vllm-moet-sm120:qwen38-20073-r2
dockerfile: Dockerfile.sm120-qwen38
launcher: docker/sm120/run-qwen38.sh
hf_models:
  - Qwen/Qwen3.8-Flash-Next-FP8
blog_url: https://thepiratelab.com/recipes/qwen38-flash-4xpro6000
---

# Recipe: Qwen3.8-Flash-Next-FP8 (177B-A6B) on 4× RTX PRO 6000

Serves the official `Qwen/Qwen3.8-Flash-Next-FP8` checkpoint (TP4, MTP `k=3`, 256K context, vision)
with **bit-exact** SM120 decode acceleration: GPU-resident TP-sharded PLE n-gram table (eliminating
the 1.2 ms/step CPU-offload `cuStreamWaitValue32` stall), pinned non-blocking PLE short-conv copies,
vLLM's CuTe-DSL skinny GEMM unlocked & tuned for `sm_120`, a custom SM120 FP8 `[32,32]`
block-scaled MoE GEMV with fused `silu*up` + UE8M0 quantization in the down pass (upgraded in `-r2`
with V2 `LDG.E.NA.128` + `L2::evict_first` kernels, `w13` −17.8% @ M=4), and bit-exact TP4 PCIe P2P
push all-reduce (`H=2560`, PDL + XOR, −15%..−31% vs NCCL, `+3.7%..+16.9%` live E2E A/B vs `-r1`).

- **Measured record (4× PRO 6000):** **`98.5 steps/s` (`10.15 ms/step`), `346 tok/s` code / `243 tok/s`
  prose C=1** vs `65 steps/s` (`228 / 137 tok/s`) on stock nightly; `12.9–13.2K` cold prefill,
  `2.28M` GPU KV tokens (`8.7× @ 262K`), needle PASS @ `27.6K` & `91.9K`, bit-exact vs Triton.
- **Deep dive:** [`docs/qwen38-sm120.md`](../docs/qwen38-sm120.md),
  [`tools/qwen38_sm120/README.md`](../tools/qwen38_sm120/README.md).

## 1. Pre-Flight Check

```bash
python3 tools/moet_preflight.py qwen38-flash-4xpro6000 --disk-path /srv
# 4 free RTX PRO 6000 (96 GB each; ~84–88 GiB/card with 32 GiB KV + GPU PLE)
nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv
nvidia-smi topo -p2p r
# Disk >= 220 GB (checkpoint ~180 GB), host RAM >= 64 GB
free -g && df -h /srv
```

## 2. Get the Image

Primary (pre-built GHCR image):

```bash
export IMAGE=ghcr.io/kacper-daftcode/vllm-moet:qwen38-20073-r2
docker pull "$IMAGE"
```

Fallback (build locally, ~4 min after base pull):

```bash
export IMAGE=vllm-moet-sm120:qwen38-20073-r2
DOCKER_BUILDKIT=1 docker build -f Dockerfile.sm120-qwen38 -t "$IMAGE" .
```

## 3. Download the Model

```bash
export MODEL_DIR=/srv/models/Qwen3.8-Flash-Next-FP8
export CACHE_DIR=/srv/cache/qwen38
hf download Qwen/Qwen3.8-Flash-Next-FP8 --local-dir "$MODEL_DIR"
```

## 4. Launch

```bash
GPUS=0,1,2,3 PORT=8000 IMAGE="$IMAGE" MODEL_DIR="$MODEL_DIR" CACHE_DIR="$CACHE_DIR" \
  docker/sm120/run-qwen38.sh
```

First start compiles `torch.compile` + FlashInfer into `CACHE_DIR` (~10 min); warm starts take
~4 min. Keep one `CACHE_DIR` per image tag (and flush it if toggling `VLLM_MOET_SM120_LL_GEMM=0`).

## 5. Post-Deploy Verification Gate

```bash
python3 tools/moet_verify.py qwen38-flash-4xpro6000 --url http://127.0.0.1:8000 --container qwen38
# Verify all three SM120 paths activated:
docker logs qwen38 2>&1 | grep -E "low-latency skinny GEMM|sm_120 MoE GEMV|moe_configs" | tail -n 10
python3 tools/sm120_perf/decode_bench.py http://127.0.0.1:8000 Qwen3.8-Flash-Next '{"enable_thinking": false}'
```

Expected: `97–99 steps/s` (~243 prose / ~346 code tok/s), `2.28M` KV tokens.

## 6. Known Gotchas

- Do **not** unset `KV_CACHE_MEMORY` (default `32 GiB`) when `PLE_OFFLOAD=0` — vLLM's start-up memory
  profile over-reports a 35 GiB compile transient and otherwise shrinks KV to ~5 GiB.
- Drop `KV_CACHE_MEMORY` to `30064771072` (`28 GiB`) if heavy image/video traffic nears VRAM limits.
- Every optimization has a runtime kill switch (`VLLM_MOET_SM120_LL_GEMM=0`,
  `VLLM_MOET_SM120_MOE_GEMV=0`, `VLLM_MOET_SM120_MOE_GEMV_V2=0`, `P2P_AR=0`, `VLLM_PLE_CPU_OFFLOAD=1`).
