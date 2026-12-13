---
id: ripple-65b-4xpro6000
model: ricursiveAI/Ripple-65B-Preview-NVFP4
hardware: 4x RTX PRO 6000 Blackwell (96 GB, sm_120)
ghcr_image: ghcr.io/kacper-daftcode/vllm-moet:ripple-r7
local_tag: vllm-moet-sm120:ripple-nightly-a2bcb565-r7
dockerfile: Dockerfile.sm120-ripple
launcher: docker/sm120/run-ripple.sh
hf_models:
  - ricursiveAI/Ripple-65B-Preview-NVFP4
  - ricursiveAI/Ripple-65B-Preview-DFlash2
blog_url: https://thepiratelab.com/recipes/ripple-65b-4xpro6000
---

# Recipe: Ripple-65B Preview (+ DFlash2) on 4× RTX PRO 6000

Ricursive's 65B dense decoder (512K context, BF16 KV) with its 4B DFlash2 drafter, accelerated on
4× PCIe Blackwell cards via PCIe P2P push all-reduce (bit-exact with NCCL), dynamic schedule-aware
DFlash2 drafting (`k=15/11/7` by batch size), two-microbatch TP decode (`DECODE_UBATCH=2`), and
opt-in GDDR7 VMM scale compression (`VMM_COMPRESS=1`).

- **Measured record:** `~740 / 3,350 / 5,800 tok/s` (C=1 / C=8 / C=32 code) with derived MXFP8
  attention weights, or `~630 / 3,050 / 5,100 tok/s` on the stock NVFP4 checkpoint; GSM8K-200 `194/200`,
  needle `6/6` to 399K.
- **Deep dive:** [`docs/ripple-sm120.md`](../docs/ripple-sm120.md).

## 1. Pre-Flight Check

```bash
python3 tools/moet_preflight.py ripple-65b-4xpro6000 --disk-path /srv
nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv
nvidia-smi topo -p2p r
# Disk >= 120 GB (or >= 180 GB if also creating derived attn-MXFP8 checkpoint), RAM >= 128 GB
free -g && df -h /srv
```

## 2. Get the Image

Primary (pre-built GHCR image):

```bash
export IMAGE=ghcr.io/kacper-daftcode/vllm-moet:ripple-r7
docker pull "$IMAGE"
```

Fallback (build locally, ~3 min after base pull):

```bash
export IMAGE=vllm-moet-sm120:ripple-nightly-a2bcb565-r7
DOCKER_BUILDKIT=1 docker build -f Dockerfile.sm120-ripple -t "$IMAGE" .
```

## 3. Download the Model & Drafter

```bash
export MODEL_DIR=/srv/models/Ripple-65B-Preview-NVFP4
export DRAFT_DIR=/srv/models/Ripple-65B-Preview-DFlash2
hf download ricursiveAI/Ripple-65B-Preview-NVFP4 --local-dir "$MODEL_DIR"
hf download ricursiveAI/Ripple-65B-Preview-DFlash2 --local-dir "$DRAFT_DIR"
```

Optional (+17% single-stream, +14% C=32): quantize the BF16 attention projections to MXFP8 once:

```bash
python3 tools/ripple_sm120/make_mxfp8_attn_checkpoint.py \
  --src "$MODEL_DIR" --dst /srv/models/Ripple-65B-Preview-NVFP4-attnMXFP8
# Then point MODEL_DIR=/srv/models/Ripple-65B-Preview-NVFP4-attnMXFP8 (and optionally VMM_COMPRESS=1)
```

## 4. Launch

```bash
GPUS=0,1,2,3 PORT=8002 IMAGE="$IMAGE" \
  MODEL_DIR="$MODEL_DIR" DRAFT_DIR="$DRAFT_DIR" \
  SPEC_TOKENS=15 SPEC_SCHEDULE='[[1,2,15],[3,8,11],[9,32,7]]' DECODE_UBATCH=2 \
  docker/sm120/run-ripple.sh
```

First start compiles `torch.compile` graphs into `CACHE_DIR` (~4 min); subsequent starts take ~2.5 min.

## 5. Post-Deploy Verification Gate

```bash
python3 tools/moet_verify.py ripple-65b-4xpro6000 --url http://127.0.0.1:8002 --container ripple-65b
python3 tools/ripple_sm120/ripple_smoke.py --url http://127.0.0.1:8002
```

Expected: `GPU KV cache: ~3.14M–3.27M tokens`, single-stream code decode ~630 tok/s (NVFP4) or ~740
tok/s (attn-MXFP8).

## 6. Known Gotchas

- Always pass previous `reasoning_content` and `tool_calls` back verbatim in multi-turn agent loops so
  prefix caching hits cleanly.
- Keep `VLLM_MOET_P2P_AR_M_MAX=128` — above 128 rows NCCL beats the P2P push kernel.
- `docker/sm120/run-ripple.sh` enables `P2P_AR=1` (PDL + XOR, one-shot <= 8, two-shot <= 128), `P2P_AR_TWOSHOT_W2=1` (+5.64 % core C=1/4/8, +8.6 % C=8, 20/20 bit-exact on source / `-r8` builds; pass `P2P_AR_TWOSHOT_W2=0` for legacy cyclic two-shot), and `VMM_COMPRESS=1` (with the fail-closed SM120 VMM `COMP_GENERIC=1` anti-P2P guard) by default; `ripple-r7` remains the live GHCR tag until `ripple-r8` is pushed. When using `DECODE_UBATCH=2`, ensure the image was built from `Dockerfile.sm120-ripple` with `_run(..., out=None)` in `p2p_allreduce_sm120.py`.
- On 12.5 GHz GDDR7 cards (`1.6 TB/s`), `DECODE_UBATCH=0` beats `DECODE_UBATCH=2` at C=32 (+3.3 %) because re-streaming weights twice costs more than the hidden PCIe all-reduce.
