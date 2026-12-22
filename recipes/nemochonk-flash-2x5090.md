---
id: nemochonk-flash-2x5090
model: mistralai/NemoChonk-Flash-422B-A24B-Preview
hardware: 2x RTX 5090 (32 GB, sm_120, >=256 GB RAM, AVX-512)
ghcr_image: ghcr.io/kacper-daftcode/vllm-moet:nemochonk-flash-r15
local_tag: vllm-moet-sm120:nemochonk-flash-r15
dockerfile: Dockerfile.sm120-nemochonk-flash-pro6000
launcher: docker/sm120/run-nemochonk-flash-2x5090.sh
hf_models:
  - mistralai/NemoChonk-Flash-422B-A24B-Preview
  - thepiratelab/NemoChonk-Flash-422B-A24B-EXL3-Trunk-d7v6
blog_url: https://thepiratelab.com/recipes/nemochonk-flash-2x5090
---

# Recipe: NemoChonk-Flash-422B-A24B (Mistral 5 Flash) MoET Hybrid on 2× RTX 5090

Serves the full `422B-A24B` Mistral 5 Flash model (**Pixtral Vision, MTP `k=2`, every routed expert
in the checkpoint's native lossless MXFP4**) on **two consumer 32 GB RTX 5090 GPUs (`sm_120`, TP=2,
64 GiB total VRAM)** and a host with `>= 256 GiB` of RAM and AVX-512 VNNI. Combining the EXL3
`7/6-bpw` dense trunk with `~1.83 GiB/card` of lossless VRAM recovery (early bit-exact BF16 gate
release, shared exact K=6 `lm_head`, compact workspaces, `SCRATCH=8`), Dynamic-Aware DP placement
(`SLOTS=94`, MTP `layer36` boosted to `200` slots), Global-Budgeted EMA promotions (`GlobEMA`),
parallel AVX-512 non-temporal bounce gather, 1-launch TP=2 `P2P_AR v5`, and the single-barrier
Zen 5 AVX-512 VNNI CPU tier (`151.2 GB/s` cold-L3), two RTX 5090 cards **outperform a single 96 GB
RTX PRO 6000 across every decode, concurrency, and prefill benchmark** using 33% less VRAM.

- **Measured record (`nemochonk-flash-r15`, 2× RTX 5090, MTP `k=2`, Pixtral Vision ON, `0` Xids):**
  - **`PROFILE=vram256k` (default, `SLOTS=94`, `262K` ctx, `295,911` 4-bit `trellis-kv` VRAM tokens):**
    **`110.8 tok/s`** (`best 110.9`, `42.8 steps/s`) `math_step`, **`71.4`** (`75.2`) `prime_check`,
    **`68.9`** (`73.5`) `code_fib`, **`70.6`** (`74.8`) Fraser greedy, **`72.7`** (`77.2`) Fraser
    sampled, **`80.4`** C=4 / **`106.8`** C=8, **`778 / 953 / 999 tok/s`** cold prefill at
    `7K / 47K / 187K` (`400 W` cap); at **`600 W OC (+300/+6000)`**: **`116.8`** (`best 120.4`)
    `math_step`, **`74.0`** `code_fib`, **`74.8`** (`77.9`) Fraser greedy, **`77.4`** (`79.3`)
    sampled, **`83.4`** C=4 / **`101.7`** C=8. **GSM8K-100 `99/100 (99.0%)`** (`85.1 tok/s`,
    identical single miss `[12]` as official 4× PRO 6000 BF16), **`KL = 0.00510`** (`top1 = 97.53%`,
    `code = 99.36%`), **3/3 NIAH (`32.8K / 131.3K / 246.1K`) PASS**, **Pixtral Vision + OCR & Tool
    Calling PASS**.
  - **`PROFILE=fp8` (`SLOTS=90`, `262K` ctx, `272,226` FP8 VRAM KV tokens):** **`108.5`** (`best
    115.1`, `400 W`) / **`107.7`** (`109.9`, `600 W`) `math_step`, **`66–74`** code/prime/Fraser
    (`79.1` best Fraser greedy), **`79.1–82.4`** C=4 / **`97.9–102.4`** C=8, **`KL = 0.00424`**
    (`top1 = 97.32%`), **32.8K NIAH PASS**.
  - **`PROFILE=vram512k` (`SLOTS=86`, `524K` ctx, `578,747` 4-bit `trellis-kv` VRAM tokens):**
    **`96.4`** (`104.8`, `400 W`) / **`105.3`** (`113.6`, `600 W`) `math_step`, **`61–73`**
    code/prime/Fraser, **`72.3`** C=4 / **`96.9`** C=8, **`KL = 0.00551`** (`top1 = 97.94%`),
    **NIAH `262.4K` PASS**.
  - **`PROFILE=1m` (`SLOTS=90`, native `1M` ctx, `1,209,545` Cold-RAM UVA `trellis-kv`, `4.07 GiB`
    RAM/rank):** **`100.3`** (`106.4`, `400 W`) / **`100.5`** (`111.9` best, `600 W`) `math_step`,
    **`62–71`** code/prime/Fraser, **`75.7–75.8`** C=4, **`KL = 0.00473`** (`top1 = 97.94%`,
    `code = 100.0%`), **32.8K NIAH PASS**.
- **Deep dive:** [`docs/nemochonk-flash-pro6000-sm120.md`](../docs/nemochonk-flash-pro6000-sm120.md),
  [`docs/benchmarks/nemochonk-flash-422b-2x5090-2026-12-21.md`](../docs/benchmarks/nemochonk-flash-422b-2x5090-2026-12-21.md).

## 1. Pre-Flight Check

```bash
python3 tools/moet_preflight.py nemochonk-flash-2x5090 --disk-path /srv
# 2 FREE 32 GB RTX 5090 cards with PCIe P2P enabled (apply https://github.com/kacper-daftcode/rtx-p2p if CNS/NS):
nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv
nvidia-smi topo -p2p r
# Host CPU: AVX-512 VNNI (Zen 4/5 Threadripper PRO / EPYC or Intel Sapphire/Emerald Rapids)
grep -m1 -o 'avx512_vnni' /proc/cpuinfo
# Host RAM >= 256 GiB (~225 GiB with all 512/512 experts cached); disk >= 540 GB
free -g && df -h /srv
```

## 2. Get the Image

Primary (pre-built GHCR image shared across all NemoChonk-Flash SM120 recipes, carrying the
`sasskit` Gate 0+1+3 patched libraries and Zen 5 `libflash_tier.so`):

```bash
export IMAGE=ghcr.io/kacper-daftcode/vllm-moet:nemochonk-flash-r15
docker pull "$IMAGE"
```

Fallback (build locally from source):

```bash
export IMAGE=vllm-moet-sm120:nemochonk-flash-r15
DOCKER_BUILDKIT=1 docker build -f Dockerfile.sm120-nemochonk-flash-pro6000 \
  --build-arg BASE_IMAGE=ghcr.io/kacper-daftcode/vllm-moet:nemochonk-r8 \
  --build-arg EXL3_IMAGE=ghcr.io/kacper-daftcode/vllm-moet:qwen4-exl3-tkv-r1 \
  -t "$IMAGE" .
```

## 3. Download the Model & EXL3 Pack, Build the Expert Store

```bash
export MODEL_DIR=/srv/models/NemoChonk-Flash-422B-A24B-Preview
export EXL3_DIR=/srv/models/NemoChonk-Flash-422B-A24B-EXL3-Trunk-d7v6
export STORE_DIR=/srv/nemochonk-flash-hybrid/store
hf download mistralai/NemoChonk-Flash-422B-A24B-Preview --local-dir "$MODEL_DIR"
hf download thepiratelab/NemoChonk-Flash-422B-A24B-EXL3-Trunk-d7v6 --local-dir "$EXL3_DIR"
python3 tools/nemochonk_sm120/flash_pro6000/build_flash_store.py \
  --model-dir "$MODEL_DIR" --store-dir "$STORE_DIR"
```

## 4. Launch

```bash
# Default: 262K context 100% in VRAM (296K tokens of 4-bit trellis-kv, SLOTS=94, fastest profile):
GPUS=0,1 PROFILE=vram256k IMAGE="$IMAGE" MODEL_DIR="$MODEL_DIR" EXL3_DIR="$EXL3_DIR" STORE_DIR="$STORE_DIR" \
  docker/sm120/run-nemochonk-flash-2x5090.sh

# 262K context with FP8 KV in VRAM (272K tokens, SLOTS=90):
GPUS=0,1 PROFILE=fp8 IMAGE="$IMAGE" MODEL_DIR="$MODEL_DIR" EXL3_DIR="$EXL3_DIR" STORE_DIR="$STORE_DIR" \
  docker/sm120/run-nemochonk-flash-2x5090.sh

# 524K context 100% in VRAM (579K tokens of 4-bit trellis-kv, SLOTS=86):
GPUS=0,1 PROFILE=vram512k IMAGE="$IMAGE" MODEL_DIR="$MODEL_DIR" EXL3_DIR="$EXL3_DIR" STORE_DIR="$STORE_DIR" \
  docker/sm120/run-nemochonk-flash-2x5090.sh

# Native 1M context (1.21M tokens in Cold-RAM UVA, ~4.07 GiB host RAM/rank, SLOTS=90):
GPUS=0,1 PROFILE=1m IMAGE="$IMAGE" MODEL_DIR="$MODEL_DIR" EXL3_DIR="$EXL3_DIR" STORE_DIR="$STORE_DIR" \
  docker/sm120/run-nemochonk-flash-2x5090.sh
```

The launcher binds `127.0.0.1:8025` by default (`BIND=""` exposes `0.0.0.0:8025`) and auto-sizes
physical CPU cores (`lscpu -p=CPU,CORE,SOCKET`, avoiding SMT siblings on AMD and Intel hosts; on
32-core 4-CCD hosts: dispatcher on CPU 1 + 29 workers `7+7+8+8`, leaving cores `0` and `8` free
for the two TP=2 GPU workers, with CCD-equal DRAM partitioning in `flash_tier`).

## 5. Post-Deploy Verification Gate

```bash
python3 tools/moet_verify.py nemochonk-flash-2x5090 --url http://127.0.0.1:8025 --container nemochonk-flash-2x5090
docker logs nemochonk-flash-2x5090 2>&1 | grep -E "Model loading|GPU KV cache size|FlashHybrid|P2P AR" | tail -n 14
```

Expected: `Model loading took 26.80 GiB` (`vram256k`) / `26.00 GiB` (`fp8`) / `25.22 GiB`
(`vram512k`) / `26.06 GiB` (`1m`), `GPU KV cache size: 295,911` / `272,226` / `578,747` /
`1,209,545`, `TP2 P2P AR H=5632/1536 ready: 64/64 sizes bit-exact vs NCCL`,
`policy=ema(every=1,cap=3,gcap=24)`, `[FlashHybrid] Smart page-cache ready ... (512/512 hot)`, `0`
Xids.

## 6. Known Gotchas

- **Linux 256 GiB page-cache compaction:** on 256 GiB hosts running Linux 7.0 with
  `vm.compaction_proactiveness=0` and `vm.watermark_boost_factor=15000`, run
  `sudo sysctl -w vm.watermark_boost_factor=0 vm.compaction_proactiveness=20 && echo 1 | sudo tee /proc/sys/vm/compact_memory`
  once before launch so all `206.39 GiB` (`512/512` experts) stay hot in RAM with zero decode disk I/O.
- **Consumer PCIe P2P:** RTX 5090 requires `rtx-p2p` for P2P All-Reduce; verify `nvidia-smi topo -p2p r`
  shows `OK` between the two selected GPUs.
- **Power / OC settings:** `600 W` figures use `600 W` PL with `+300` GPC / `+6000` GDDR7 offsets;
  both are host settings, not part of the image or launcher.
- **Prefill chunk size:** `MAX_NUM_BATCHED_TOKENS=2048` and `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=256`
  keep 246K–262K NIAH prefills and `C=8` runs safely inside 32 GiB per card.
- **Prefix caching is off** (`--no-enable-prefix-caching`).
