---
id: nemochonk-flash-4x5090
model: mistralai/NemoChonk-Flash-422B-A24B-Preview
hardware: 4x RTX 5090 (32 GB, sm_120, >=256 GB RAM, AVX-512)
ghcr_image: ghcr.io/kacper-daftcode/vllm-moet:nemochonk-flash-r14
local_tag: vllm-moet-sm120:nemochonk-flash-r14
dockerfile: Dockerfile.sm120-nemochonk-flash-pro6000
launcher: docker/sm120/run-nemochonk-flash-4x5090.sh
hf_models:
  - mistralai/NemoChonk-Flash-422B-A24B-Preview
  - thepiratelab/NemoChonk-Flash-422B-A24B-EXL3-Trunk-d7v6
blog_url: https://thepiratelab.com/recipes/nemochonk-flash-4x5090
---

# Recipe: NemoChonk-Flash-422B-A24B (Mistral 5 Flash) MoET Hybrid on 4× RTX 5090

Serves the full `422B-A24B` Mistral 5 Flash model (**Pixtral Vision, MTP `k=3`, every routed expert
in the checkpoint's native lossless MXFP4**) on **four consumer 32 GB RTX 5090 GPUs (`sm_120`, TP=4,
128 GiB total VRAM)** and a host with `>= 256 GiB` of RAM and AVX-512 VNNI. With the EXL3 `7/6-bpw`
dense trunk (`~5.2 GiB/card` at TP=4), host-RAM UVA `tok_embeddings`, and 4× sharded zero-sync H2D
staging (`2.79 MiB`/expert/card), each GPU holds `~20 GiB` of resident MXFP4 experts (`SLOTS=200`,
`MTP layer36` boosted to `400` slots) — **more resident expert VRAM and 4× the HBM bandwidth of a
single 96 GB RTX PRO 6000** — while Dual-Stream Hybrid Overlap runs resident GPU `moe_w4a8` on
`moe_side_stream` concurrently with `Mixer + shared_experts` on high-priority `main_stream` and the
zero-spill 8-bit `vpdpbusd` AVX-512 VNNI CPU tier computes misses concurrently with both.

- **Measured record (`nemochonk-flash-r14`, 4× RTX 5090, MTP `k=3`, Pixtral Vision ON, `0` Xids):**
  - **`PROFILE=fp8` (default, `SLOTS=200`, `262K` ctx, `271,080` FP8 VRAM KV tokens):**
    **`180.3 tok/s`** (`best 211.6`; peak **`247.8`** at `SLOTS=212`) `math_step`, **`101.3`**
    (`116.6`) `prime_check`, **`95.9`** (`110.2`) `code_fib`, **`108.4`** Fraser greedy, **`101.0`**
    Fraser sampled, **`123.9`** C=4 / **`178.0`** C=8, **`562 / 775 / 1,057 tok/s`** cold prefill at
    `7K / 47K / 187K` (`400 W` cap); at **`600 W OC (+300/+6000)`**: **`196.3`** `math_step`,
    **`113.9`** Fraser greedy, **`107.6`** sampled, **`195.7`** C=8, **`769 / 1,017 tok/s`** cold
    prefill (`7K / 47K`). **GSM8K-100 `99/100 (99.0%)`** (identical single miss `[12]` as official
    4× PRO 6000 BF16), **`KL = 0.00383`** (`top1 = 97.32%`, `code = 100.0%`), **3/3 NIAH
    (`32.8K / 131.3K / 246.1K`) PASS**, **Pixtral Vision + OCR & Tool Calling PASS**.
  - **`PROFILE=vram512k` (`SLOTS=192`, `524K` ctx, `586,086` tokens of 4-bit `trellis-kv` in VRAM):**
    **`148.9`** (`400 W`) / **`176.8 tok/s`** (`600 W`) `math_step`, **`94–99`** (`400 W`) /
    **`96–104`** (`600 W`) code & Fraser greedy, **`113–118`** C=4 / **`173–178`** C=8, **`KL =
    0.00498`** (`top1 = 97.73%`), **NIAH `262.4K` PASS**.
  - **`PROFILE=1m` (`SLOTS=200`, native `1M` ctx, `1,215,126` Cold-RAM UVA `trellis-kv`, `4.04 GiB`
    RAM/rank):** **`158.1`** (`best 167.7`, `400 W`) / **`172.1` best** (`600 W`) `math_step`,
    **`86–105`** code/prime/Fraser, **`KL = 0.00442`** (`top1 = 97.53%`), **32.8K NIAH PASS**.
- **Deep dive:** [`docs/nemochonk-flash-pro6000-sm120.md`](../docs/nemochonk-flash-pro6000-sm120.md),
  [`docs/benchmarks/nemochonk-flash-422b-4x5090-2026-12-21.md`](../docs/benchmarks/nemochonk-flash-422b-4x5090-2026-12-21.md).

## 1. Pre-Flight Check

```bash
python3 tools/moet_preflight.py nemochonk-flash-4x5090 --disk-path /srv
# 4 FREE 32 GB RTX 5090 cards with PCIe P2P enabled (apply https://github.com/kacper-daftcode/rtx-p2p if CNS/NS):
nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv
nvidia-smi topo -p2p r
# Host CPU: AVX-512 VNNI (Zen 4/5 Threadripper PRO / EPYC or Intel Sapphire/Emerald Rapids)
grep -m1 -o 'avx512_vnni' /proc/cpuinfo
# Host RAM >= 256 GiB (~225 GiB with all 512/512 experts cached); disk >= 540 GB
free -g && df -h /srv
```

## 2. Get the Image

Primary (pre-built GHCR image shared with the RTX PRO 6000 recipes, carrying the `sasskit` Gate
0+1+3 patched libraries):

```bash
export IMAGE=ghcr.io/kacper-daftcode/vllm-moet:nemochonk-flash-r14
docker pull "$IMAGE"
```

Fallback (build locally from source):

```bash
export IMAGE=vllm-moet-sm120:nemochonk-flash-r14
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
# Default: 262K context with FP8 KV in VRAM (fastest C=1/C=4/C=8 & prefill):
PROFILE=fp8 IMAGE="$IMAGE" MODEL_DIR="$MODEL_DIR" EXL3_DIR="$EXL3_DIR" STORE_DIR="$STORE_DIR" \
  docker/sm120/run-nemochonk-flash-4x5090.sh

# 524K context 100% in VRAM (586K tokens of 4-bit trellis-kv):
PROFILE=vram512k IMAGE="$IMAGE" MODEL_DIR="$MODEL_DIR" EXL3_DIR="$EXL3_DIR" STORE_DIR="$STORE_DIR" \
  docker/sm120/run-nemochonk-flash-4x5090.sh

# Native 1M context (1.22M tokens in Cold-RAM UVA, ~4.04 GiB host RAM/rank):
PROFILE=1m IMAGE="$IMAGE" MODEL_DIR="$MODEL_DIR" EXL3_DIR="$EXL3_DIR" STORE_DIR="$STORE_DIR" \
  docker/sm120/run-nemochonk-flash-4x5090.sh
```

The launcher binds `127.0.0.1:8024` by default (`BIND=""` exposes `0.0.0.0:8024`) and auto-sizes
the CPU worker pool by physical core count (on 32-core 4-CCD hosts: dispatcher on CPU 1 + 27 workers
at 7 cores/CCD, leaving cores `0, 8, 16, 24` free for the 4 TP=4 GPU worker processes).

## 5. Post-Deploy Verification Gate

```bash
python3 tools/moet_verify.py nemochonk-flash-4x5090 --url http://127.0.0.1:8024 --container nemochonk-flash-4x5090
docker logs nemochonk-flash-4x5090 2>&1 | grep -E "Model loading|GPU KV cache size|FlashHybrid|P2P AR" | tail -n 14
```

Expected: `Model loading took 25.35 GiB` (`fp8`) / `24.56 GiB` (`vram512k`) / `25.37 GiB` (`1m`),
`GPU KV cache size: 271,080` / `586,086` / `1,215,126`, `P2P AR V5 H=5632/1536 ready: 64/64 sizes
bit-exact vs NCCL`, `[FlashHybrid] Smart page-cache ready ... (512/512 hot)`, `0` Xids.

## 6. Known Gotchas

- **Linux 256 GiB page-cache compaction:** on 256 GiB hosts running Linux 7.0 with
  `vm.compaction_proactiveness=0` and `vm.watermark_boost_factor=15000`, fragmented free memory can
  cause `kswapd0` to evict XFS large-folio store pages prematurely. Run
  `sudo sysctl -w vm.watermark_boost_factor=0 vm.compaction_proactiveness=20 && echo 1 | sudo tee /proc/sys/vm/compact_memory`
  once before launch to keep all `206.39 GiB` (`512/512` experts) hot in RAM with zero decode disk I/O.
- **Consumer PCIe P2P:** RTX 5090 requires `rtx-p2p` for P2P All-Reduce; verify `nvidia-smi topo -p2p r`
  shows `OK` across all four cards.
- **Power / OC settings:** `600 W` figures use `600 W` PL with `+300` GPC / `+6000` GDDR7 offsets;
  both are host settings, not part of the image or launcher.
- **Prefill chunk size:** `MAX_NUM_BATCHED_TOKENS=2048` is the default so 252K–262K prefills and
  `C=8` runs stay comfortably inside 32 GiB per card.
- **Prefix caching is off** (`--no-enable-prefix-caching`).
