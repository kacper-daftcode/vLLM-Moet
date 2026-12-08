# B300 (`sm_103a`) microarchitecture — measured execution map, `tcgen05` formats and L2 laws

Companion to [`docs/sm120-alu-subunits.md`](sm120-alu-subunits.md) for NVIDIA B300 SXM6 AC
(`sm_103a`, CC 10.3, 148 SMs, `232,448 B` max dynamic SMEM/CTA, `126.5 MiB` 16-way L2,
`79.0625 MiB` max persisting L2, CUDA 13.3). Every rule below is backed by live 148-SM
silicon measurements, `cuobjdump -sass` emission audits, FP64 reference checks, and
`compute-sanitizer --tool memcheck` (`0 errors`), with tooling under `tools/k3_b300/`.

## 1. SMSP execution-port map (`sm_103a` vs `sm_120`)

Measured with 16 warps (4 warps/SMSP, paired via `warp & 4` so 2 warps of class A share every
scheduler with 2 warps of class B) and verified end-to-end on paired cold-L2 AB/BA kernels
(`tools/k3_b300/sm103a_microarch/k3_prefill_ffma2_credux_bench.cu`):

| pairing / instruction | measured B300 (`sm_103a`) behavior | kernel-design rule |
|---|---|---|
| `FFMA2` / `FMUL2` / `FADD2` \| `MUFU.EX2` (FP32) | **`1.85×`** overlap; `1× FFMA2 : 2× MUFU.EX2` sustains **`4.12–5.46` hw cy/EX2** (`0` `S>=6` drain stalls) | Always pack FP32 softmax/rescale math into `fma/mul/add.rn.f32x2` around FP32 `MUFU.EX2`. |
| `FFMA2` / `FMUL2` / `FADD2` × `IMAD` / `HFMA2` (`d=1`) | **`0%` overlap** (full serialization; `FFMA2` occupies both 16-wide FP32 pipes for 2 cycles) | Keep `IMAD` (including `IMAD.MOV`) and `HFMA2`/`HMUL2`/`HADD2` separated from `FFMA2` loops. |
| `IMAD` \| `LOP3` and `IMAD` \| `SHF` | **`0.94`** (`IMAD\|LOP3`) and **`0.92`** (`IMAD\|SHF`) dual-issue (vs `0.66` `IMAD\|LOP3` on `sm_120`) | Same-SMSP `IMAD\|LOP3` runs **`1.3891×`** faster (`-28.01%`, `15/15` AB/BA) than serialized `FFMA2\|IMAD`. |
| `MUFU.EX2.BF16x2` / `F16x2` | **`1.00×`** raw element rate, **`+30%` latency** (`18.69` vs `14.38 cy`), **`-9.86%` FA4 / `-18.75%` K3 softmax regression** (`0/15` wins) | Never emit `MUFU.EX2.BF16x2`/`F16x2`; accuracy also degrades by `2,238×–10,870×` vs FP32 `MUFU.EX2`. |
| `CREDUX.MAX.F32` (`redux.sync.max.f32`) | **`3.68×–4.04×`** faster than 5-stage `SHFL.BFLY + FMNMX` (`0.000e+00` bit diff, `15/15` wins) | Replace cross-lane warp-max `SHFL.BFLY + FMNMX` trees with `redux.sync.max.f32`. |

### Live B300 K3 prefill softmax + O-rescale AB/BA verification

`tools/k3_b300/sm103a_microarch/k3_prefill_ffma2_credux_bench.cu` (`592` CTAs × `256` threads =
2 warps/SMSP across all 148 SMs, `64` tiles, `15`-rep cold-L2 AB/BA with `256 MiB` L2 flush,
`memcheck` `0 errors`, FP64 CPU reference `max_abs_err <= 3.16e-8` on FP32 arms):

| causal step | baseline median | treatment median | speedup | wall Δ | AB/BA wins |
|---|---:|---:|---:|---:|---:|
| `A -> B`: scalar `FFMA/FMUL/FADD` → packed `FFMA2/FMUL2/FADD2` | `114.69 µs` | `104.45 µs` | **`1.0980×`** | `-8.93%` | `15/15` |
| `B -> C`: 5-stage `SHFL.BFLY+FMNMX` → `CREDUX.MAX.F32` | `104.45 µs` | `79.87 µs` | **`1.3077×`** | `-23.53%` | `15/15` |
| `A -> C`: combined K3 prefill baseline → `FFMA2 + CREDUX` | `114.69 µs` | `79.87 µs` | **`1.4359×`** | `-30.36%` | `15/15` |
| `C -> D` (negative control): FP32 `MUFU.EX2` → `MUFU.EX2.BF16x2` | `79.87 µs` | `98.30 µs` | **`0.8125×`** | `+23.08%` | `0/15` |
| `G0 -> G1`: isolated 32-lane row-coop max (`SHFL5` → `CREDUX`) | `331.74 µs` | `90.08 µs` | **`3.6828×`** | `-72.85%` | `15/15` |
| `H0 -> H1`: same-SMSP `FFMA2\|IMAD` (0% overlap) → `IMAD\|LOP3` | `102.37 µs` | `73.70 µs` | **`1.3891×`** | `-28.01%` | `15/15` |

On a full 148-SM warp-specialized FlashAttention-4 kernel (`Hdim=128`, `SeqLen=8192`, `2,368`
CTAs, `UBLKCP + UTCHMMA` + TMEM double-buffering), the three isolated steps (`LDTM 16x256b -> 32x32b`,
`FFMA -> FFMA2`, `SHFL5 -> CREDUX`) yield `1.0632×`, `1.0364×`, and `1.0173×` (`1.1235×` E2E,
`15/15` wins), while swapping `MUFU.EX2` to `BF16x2` regresses E2E by `+9.86%` (`0/15` wins).

## 2. TMEM (`tcgen05`) bandwidth, dual-port overlap and `E8M25` accumulation

- **`LDTM.16x256b` `2.25×` readback cliff:** `LDTM.32x32b.x32` sustains **`435.6 B/cy/SM`**
  (and `LDTM.32x32b.x32.F32.MAX.STAT` fuses hardware row-max during the read), whereas
  `LDTM.16dp256bit.x8` drops to **`181.8–193.6 B/cy/SM`** (`2.25×` slower). Split half-warp
  `LDTM.16dp32bit_t0_t15`/`t16_t31` doubles TMEM load issue count.
- **Dual-port TMEM concurrency:** issuing `tcgen05` MMA (`UTCHMMA` / `UTCQMMA` / `UTCOMMA`) on
  1 tensor warp concurrently with 4 epilogue/softmax warps streaming `LDTM.32x32b.x32` at
  `408 B/cy/SM` causes **`+0.0%`** slowdown on the Tensor Core pipe.
- **Hardware-sleeping `mbarrier`:** use 3-operand `mbarrier.try_wait.parity ..., 10000000`
  instead of 2-operand busy-poll loops to eliminate SMEM/SMSP spin contention.
- **Native FP8 `E8M25` accumulator:** B300 `UTCQMMA` carries a 25-bit mantissa accumulator
  (no Hopper `E8M13` truncation). Removing periodic `K=128` CUDA-core FP32 promotion cuts
  `K=4096` FP8 GEMM latency by `-43.86%` (**`1.7813×`**, `680.65 -> 1,212.42 TFLOPS`, `15/15`).

## 3. Opt-in `tcgen05` runtime `idesc` format selectors

Implemented in `tools/k3_b300/sm103a_microarch/tcgen05_formats.cuh` and `tcgen05_formats.py`
(default OFF; opt in via `VLLM_MOET_B300_TCGEN05_FORMAT=<name>`). All formats below were verified
live on 148-SM B300 silicon (`compute-sanitizer --tool memcheck` `0 errors`, exact 256-byte and
16-nibble sweeps, `128 × 128` 4096-MMA throughput parity):

| format (`VLLM_MOET_B300_TCGEN05_FORMAT`) | `tcgen05` kind & `idesc` (`af, bf, sf, ksz`) | live B300 exactness | live B300 rate (148 SMs) | guardrail |
|---|---|---|---|---|
| `mxfp8` (default FP8) | `mxf8f6f4.block_scale` (`0, 0, UE8M0, 0`) | standard E4M3 baseline | `4,414.3 TFLOPS` (`K=32`) | clamp `±448.0` (`0x7E`/`0xFE`) |
| `mx_e3m4` | `mxf8f6f4.block_scale` (`2, 2, UE8M0, 0`) | `0/254` finite diffs; `0x7F`/`0xFF` = hw `NaN`; `+6.02 dB` (`4.00×↓` MSE) | `4,407.4 TFLOPS` (`K=32`, 100%) | **mandatory `[-30.0, +30.0]` hard clamp** (`0x7E`/`0xFE`) |
| `nvfp4` (default FP4) | `mxf4nvf4.block_scale.block16` (`1, 1, UE4M3, 0`) | standard E2M1 baseline | `8,832.5 TFLOPS` (`K=64`) | block16 two-level scaling |
| `nvint4` / `nvint4_ue8m0` | `mxf4nvf4.block_scale.block16` (`0, 0, UE4M3/UE8M0, 0`) | `0/16` nibble diffs (`{-7..+7}`) | `8,846.2 TFLOPS` (`K=64`, 100%) | **block16 only** (`block32` `.E8` 2X traps `CUDA 715`) |
| `mix_fp4_e0m3_e2m1` | `mxf4nvf4.block_scale.block16` (`0, 1, UE4M3, 0`) | `0/16` nibble diffs (`E0M3 × E2M1` in 1 MMA) | `8,816.8 TFLOPS` (`K=64`, 100%) | block16 only |
| `mxfp4_k64` → `mxfp4_k96` | `mxf4.block_scale.block32` (`1, 1, UE8M0, 0→1`) | `64.0` → `96.0` exact dot product | `8,818.7` → **`8,918.4 TFLOPS`** (`+1.13%`, `-33%` issues) | requires `sfa_id = sfb_id = 0`, `mxf4.block32` only |
| `w6a8_e2m3_e3m4` | `mxf8f6f4.block_scale` (`3, 2, UE8M0, 0`) + TMA `16U6_ALIGN16B` (`SWIZZLE_128B`) | **`8,192/8,192`** BF16 exact vs FP64 (`max_abs=0`); 800-step eager `4.3966` (`+0.69%` vs BF16) | **`8,456 Gelem/s`** TMA (`1.258×`); `1.03–1.04×` E2E (`74/75`) @ `-24.2%` weight VRAM | **`af=3` = `E2M3`**, `af=4` = `E3M2`; `expect_tx = 12,288` (GMEM bytes, NOT `16,384` SMEM!) |

### Epilogue, Q-pipe ALU and Cluster-Fabric Laws (`sm103a_epilogue_and_fabric.cuh`)

- **Undocumented 4-wide FP8/E3M4/FP6/E8 vector ALU (`QFMA4 0x27b`, `QMUL4 0x27c`, `QADD4 0x27d`, `sm_103a`-only):**
  `QFMA4` sustains **`167.70 TFLOPS`** (`2.26× FFMA2`, `2.21× HFMA2`), `QMUL4` `104.57 TFLOPS`, `QADD4` `94.43 TFLOPS`
  (with live `E3M4x4` and `E8x4` `UE8M0` scale multiply/FMA; `E2M1`/`E0M3` trap `CUDA 715`). Forms a **3rd concurrent
  SMSP pipe**: `QMUL4 | FFMA2 = 89%`, `QADD4 | FFMA2 = 90%`, `QFMA4 | FFMA2 = 57%`, `Q* | MUFU.EX2 = 86–87%`, while
  `Q* × HFMA2 = 0%` (strict serialization).
- **Official PTX 9.1 TMEM absmax epilogue (`tcgen05.ld.red.sync.aligned.32x32b.{x32,x16}.max.abs.f32`, zero SASS patching):**
  verified on full 148-SM TMA-store quantizing epilogues (`memcheck 0 errors`, `0` bit diffs):
  **Block-32 FP8 E4M3 (`.x32.max.abs + TMA`) = `1.1368×` (`-12.03%`, `15/15`)**,
  **Block-16 NVFP4 E2M1 (`.x16.max.abs + TMA`) = `1.1843×` (`-15.56%`, `15/15`)**.
- **`Cluster=2 → Cluster=4` hardware fabric cliff:** intra-TPC **`Cluster=2`** peaks at **`12,197 GB/s`** effective TMA
  multicast and **`35.5 GB/s/SM`** DSMEM ring; `Cluster=4/8/16` drops `-22%` to a flat **`9,532 GB/s` (`66.2 GB/s/SM`)**
  GPC NoC wall (`16.4–18.9 GB/s/SM` DSMEM, `0` cross-die NV-HBI hops even at `Cluster=16`).
- **Hardware TMA BF16 reduction (`UBLKRED.ADD.NOFTZ.BF16`):** **`5,465–5,703 GB/s`** vs `4,371–4,522 GB/s` `atomicAdd`
  (**`+25–26%`** at `Split-K=4..32`, zero SM ALU cost; SM120 is `0.92–1.04×`).
- **Fair `TMA 2D GATHER4` vs `LDG+STS` (swizzled SMEM) crossover:** below `512 B` (`128B`/`256B`), `LDG+STS` wins
  `1.30–1.59×` (`4,098` vs `2,570` and `5,703` vs `4,369 GB/s`); at **`>= 512 B`** (DeepSeek MLA `512 B` & `1024 B`),
  4-stage `L2_256B` `int4`-indexed `TMA GATHER4` reaches **`1.000×` parity (`5,699` / `5,962 GB/s`)** at `0%` consumer-warp cost.

## 4. L2 16-way half-L2 cliff, streaming-write RFO bypass and dynamic dual-die probing

Implemented in `tools/k3_b300/l2_persist_k3.py` (100% backward-compatible defaults):

- **16-way `126.5 MiB` physical mechanism behind `Q12_B300_SAFE_L2_PERSIST_MB = 48`:** B300's
  `132,644,864 B` (`126.5 MiB`) L2 comprises **16 ways × `7.90625 MiB/way`** (`8,290,304 B/way`),
  with the hardware max persisting cap at `10/16` ways (`79.0625 MiB`). The half-L2 write-partition
  cliff sits at **`8/16` ways = `63.25 MiB`**. Live B300 paired AB/BA (`256 MiB` `st.global.v4.b32`
  and `256 MiB` R+W copy, cold L2, 15 reps):
  - `0..20 MiB` (`<= 2.5/16` ways): full **`6,246.2 GB/s`** pure `STG` (`0.00%` write tax) and
    **`6,551.0 GB/s`** R+W copy (`+2.42%` over `6,396.2 GB/s` baseline).
  - `48 MiB` (`<= 7/16` ways, strictly `< 63.25 MiB`): stays on the safe side of the half-L2 cliff
    (`6,134.3 GB/s` R+W copy, `-4.1%`), preserving full `-25.0%` KDA re-read residency when
    co-resident with Q12 VMM-compressed MoE arenas.
  - `64 MiB` (`9/16` ways, `> 63.25 MiB` cliff): pure `STG` collapses **`-51.2%`** (`43.01 -> 88.06 µs`,
    `6,246 -> 3,048 GB/s`) and R+W copy drops **`-35.7%`** (`6,396 -> 4,111 GB/s`). At `72 MiB`,
    pure `STG` falls **`-55.4%`** (`2,789 GB/s`) and R+W copy falls **`-48.1%`** (`3,318 GB/s`).
- **Opt-in streaming-write RFO bypass (`VLLM_MOET_B300_STREAMING_WRITE_WINDOW_MB`, default `0`):**
  legal range **`4..20 MiB`** on `sm_103a`, setting `hitProp = CU_ACCESS_PROPERTY_PERSISTING` and
  `missProp = CU_ACCESS_PROPERTY_STREAMING` (1) via `k3_streaming_write_rfo_bypass_window()`. On
  live B300 paired AB/BA (`16 MiB` hot re-read + `256 MiB` streaming `STG`, 15 reps), a `16 MiB`
  or `20 MiB` window holds `STG` at `0.00%` overhead (`43.01 µs`) while cutting hot re-read latency
  by **`-19.75%` to `-20.00%`** (`10.24 -> 8.19 µs`, `15/15` wins; `-3.85%` combined, `14/15` wins).
  Fails closed (`0` bytes) outside `4..20 MiB`, on non-`sm_103a`, or when `active_persist_mb + window_mb`
  exceeds the safe `48 MiB` budget.
- **Dynamic per-device `%smid -> die` probing (`probe_smid_to_die_map()`):** B300 dual-die parts
  exhibit per-card asymmetric floorsweeping — live probing on a 148-SM B300 measured **`76` SMs on
  Die 0 vs `72` SMs on Die 1** (NOT `74 + 74`, and `% 16` striping shifts to `% 14` above SM 65;
  static `< 74` labels agree on only `78/148` SMs). Anchoring an acquire/release GPU ping-pong probe
  on the flag's home L2 die separates intra-die (`886.9 cyc` median) from cross-die NV-HBI
  (`1,474.0 cyc` median) with a **`455.4 cyc`** clean boundary gap and **`0/16` cross-die 8-CTA
  hardware clusters**. Never hardcode static `% 16` or `< 74` die maps.

## 5. Toolkit & scheduler guardrails

- **SASS auditor:** `python3 tools/k3_b300/sm103a_microarch/sass_audit_sm103a.py <file.sass|bin> [--json] [--strict]`
  parses both `cubit --frozen` SASS and `cuobjdump -sass` (decoding Blackwell 64-bit upper control
  words for exact `S`/`Y` stalls) and audits all five laws (`LDTM_16X256B_CLIFF`,
  `FFMA2_IMAD_HFMA2_HAZARD`, `MUFU_EX2_B2B_STALL`, `MUFU_EX2_BF16X2_TRAP`,
  `SCALAR_FP32_OR_SHFL_MAX`).
- **`cubit` Q11 scheduler anti-pairing (`tools/k3_b300/warpspec_tcgen05_kda/q11_cubit_sched.py`):**
  Mode B preserves `Q11_FFMA2_ANTIPAIR_MIN_STALL = 2` on any `d=1` `FFMA2/FMUL2/FADD2 ×
  {IMAD, HFMA2, HMUL2, HADD2}` pair, and Mode A provides `check_sm103a_ffma2_antipair_budget()` and
  opt-in `verify_mode_a_frozen_sass(..., reject_ffma2_antipair=True)`.
