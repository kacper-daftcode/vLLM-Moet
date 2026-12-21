---
id: nemochonk-flash-4xpro6000-turbo
model: mistralai/NemoChonk-Flash-422B-A24B-Preview
hardware: 4x RTX PRO 6000 Blackwell (96 GB, sm_120)
local_tag: vllm-moet-sm120:nemochonk-flash-r13
dockerfile: Dockerfile.sm120-nemochonk-flash-pro6000
launcher: docker/sm120/run-nemochonk-flash-4gpu-turbo.sh
hf_models:
  - mistralai/NemoChonk-Flash-422B-A24B-Preview
---

# Recipe: NemoChonk-Flash-422B-A24B Turbo on 4× RTX PRO 6000

Serves the full `422B-A24B` Mistral 5 Flash model **100% resident on four RTX PRO 6000s (`sm_120`, TP=4, `56.78 GiB/card`) with Pixtral Vision and MTP `k=3`**. All 37 layers of routed experts stay native lossless MXFP4 on the GPUs (`51.6 GiB/card`); the dense trunk runs from the Hessian-calibrated EXL3 `7/6-bpw` pack (`12.83 GiB`) + real-Hessian `K=4` draft `lm_head` with **277 `cubit` SM120 direct SASS cubins**, **5 `sasskit` Gate 0+1+3 patched `.so` binaries**, dual-stream co-residency-tuned SM120 kernels (`moe_w4a8` V5.4, 256-bit `gate_hmma256`, 1-launch `gdp_pre_smalln_fused`, fused `Indexer V3 + Remap`, `sparse_mqa_fp8_v3`, `0 B`-SMEM `zplane_muon_v3`, `p2p_ar_wide` V5 `M<=16` fused Twoshot-Wide & `4 MiB` `M<=32` AllGather), and zero-VRAM UVA `tok_embeddings`, doubling the FP8 GPU KV pool to **`3.65M` tokens (`3.48×` concurrency @ 1M context)** while beating the BF16 `-r8` step rate by **`+60.8%`** (`153.4` vs `95.4 steps/s`) even at a 400 W cap.

- **Measured record (`nemochonk-flash-r13`, 4× PRO 6000, 400 W cap, MTP `k=3`, Vision ON, `0` Xids):**
  - **C=1 decode:** **`153.1–153.4 steps/s`** (`6.52 ms/step`, **`+39.3%`** vs `r9`), **`446.5–487.7 tok/s`** `math_step`, **`380.3–407.1`** `code_fib`, **`388.1–429.7`** `prime_check`, **`323.6–332.4`** (best `347.7`) / **`294.0–302.6`** Fraser greedy / sampled.
  - **Concurrent & prefill:** **`686.7 tok/s`** C=4 (`per-req 245.8 tok/s`, **`+31.1%`** vs `r9`), **`769.5 tok/s`** C=8 (`per-req 145.7`, `300.4` batch st/s, **`+19.2%`** vs `r9`), **`6.75K / 8.45K–8.52K tok/s`** cold prefill at `5K / 32K`.
  - **Quality:** **`KL = 0.00322–0.00388`** (`top1 = 97.1–98.1%`, `code = 100%`) vs official BF16, **NIAH 32K PASS (`4.02 s`)**, Tool Calling (`0.34 s`) PASS.
- **Deep dive:** [`docs/nemochonk-flash-pro6000-sm120.md`](../docs/nemochonk-flash-pro6000-sm120.md), [`docs/benchmarks/nemochonk-flash-422b-pro6000-2026-12-19.md`](../docs/benchmarks/nemochonk-flash-422b-pro6000-2026-12-19.md).

## 1. Build Image

```bash
DOCKER_BUILDKIT=1 docker build -f Dockerfile.sm120-nemochonk-flash-pro6000 \
  -t vllm-moet-sm120:nemochonk-flash-r13 .
```

## 2. Launch

```bash
export MODEL_DIR=/srv/models/NemoChonk-Flash-422B-A24B-Preview
export EXL3_DIR=/srv/models/NemoChonk-Flash-422B-A24B-EXL3-Trunk-d7v6

# Default — 1M context, 3.65M FP8 GPU KV (3.48x concurrency @ 1M):
GPUS=0,1,2,3 PROFILE=fp8 MODEL_DIR="$MODEL_DIR" EXL3_DIR="$EXL3_DIR" \
  docker/sm120/run-nemochonk-flash-4gpu-turbo.sh

# Ultra-high-concurrency 4-bit trellis-kv profile (~6M+ VRAM KV):
GPUS=0,1,2,3 PROFILE=trellis1m MODEL_DIR="$MODEL_DIR" EXL3_DIR="$EXL3_DIR" \
  docker/sm120/run-nemochonk-flash-4gpu-turbo.sh
```

## 3. Verification Gate

```bash
curl -sf http://127.0.0.1:8024/v1/models | jq .
docker logs nemochonk-flash-4gpu-turbo 2>&1 | grep -E "Model loading|GPU KV cache size|P2P AR" | tail -n 10
```

Expected: `Model loading took 56.28 GiB`, `GPU KV cache size: 3,648,719 tokens (3.48x)`, `P2P AR H=5632/1536 64/64 bit-exact`, `0` Xids.
