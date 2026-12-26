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
| `FFMA2_R_R_R_R` (3 distinct vector register sources, no `.reuse`) | **`3.00 cy/FFMA2`** RF read-port wall (`6.00/12.00 cy` at `2w/4w`, zero mod-8 bank conflict); any single `.reuse` + `yield=1` hits **`2.125 cy/FFMA2`** (`4.25/8.53 cy`, **`+41.2%`**; `yield=0` nullifies `.reuse`); **`FFMA2_R_R_UR_R`** hits the **`2.00 cy/FFMA2`** floor (`4.00/8.02 cy`, **`+50.5%`** vs `r=0`, **`+6.4%`** over `.reuse`) | Hoist invariants to `UR` (`FFMA2_R_R_UR_R`, zero `.reuse` needed) or apply `.reuse` with `yield=1` (NO-YIELD). |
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

- **`STTM.16x256b` `3.24×` write cliff and `LDTM.16x256b` `2.78×` readback cliff (equal `16 KB/it`):**
  Measured across all 148 SMs (`4 warps/CTA`, `1,000` iters) at equal `16 KB` payload per iteration:
  `STTM.32x32b.x32` sustains **`800.4 B/cy/SM`** (`20.47 cy`) vs **`247.4 B/cy/SM`** (`66.23 cy`)
  for `STTM.16x256b.x8` (**`3.24×` slower**; `8 KB/it` `STTM.16x256b.x4` hits the same
  `250.3 B/cy/SM` ceiling). On the read side, `LDTM.32x32b.x32` sustains **`607.9 B/cy/SM`**
  (`26.95 cy`, and `LDTM.32x32b.x32.F32.MAX.STAT` fuses hardware row-max during the read) vs
  **`218.6 B/cy/SM`** (`74.95 cy`) for `LDTM.16x256b.x8` (**`2.78×` slower**; `LDTM.16x256b.x4` =
  `236.1 B/cy/SM`). Split half-warp `LDTM.16dp32bit_t0_t15`/`t16_t31` doubles TMEM load issue count.
- **Dual-port TMEM concurrency (`LDTM` and `STTM`):** issuing `tcgen05` MMA (`UTCHMMA` / `UTCQMMA` /
  `UTCOMMA`) on 1 tensor warp concurrently with 4 epilogue/softmax warps streaming `LDTM.32x32b.x32`
  at `408 B/cy/SM` causes **`+0.0%`** slowdown on the Tensor Core pipe; concurrent `STTM.32x32b.x32`
  incurs only **`+1.7%`** MMA slowdown.
- **`tcgen05.cp.128x256b` (`UTCCP`) bottleneck and `tcgen05.alloc`/`dealloc` latency:** SMEM→TMEM
  `tcgen05.cp.128x256b` (`UTCCP`) sustains only **`53.7–63.7 B/cy/SM`** (`12.6–14.9×` slower than
  `STTM.32x32b.x32`) and stalls concurrent `tcgen05.mma` by **`+37.2%`** (vs **`+1.7%`** for
  dual-port `STTM`). Batch scale-factor copies outside the MMA inner loop or feed TMEM through
  `LDS + STTM.32x32b` for bulk writes. Dynamic TMEM `tcgen05.alloc` / `tcgen05.dealloc` latency
  measures **`172–208 cy`**.
- **Clean zero-atomic SMEM priority under `tcgen05` MMA:** under concurrent 4-warp
  `LDS.128`/`STS.128` traffic (`%clock64`-verified nesting, zero polling atomics), `tcgen05.mma`
  suffers **`+0.00%`** slowdown (`128.14 cy/MMA` for `M128xN256 FP8`, `64.14 cy/MMA` for
  `M128xN128 FP8`), while `LDS.128` retains **`96.3%`** bandwidth under `M128xN256`
  (`229.0 → 220.5 B/cy/SM`, `1.038×`; **`87.3%`** / `199.9 B/cy/SM`, `1.145×` under `M128xN128`)
  and `STS.128` retains **`99.6%`** bandwidth (`108.1 → 107.7 B/cy/SM`, `1.004×`). There is **no
  `5.8×` SMEM starvation** when polling atomics (`atomicAdd`) are absent from the SMEM loop.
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
| `w4a8_e2m1_e3m4` / `w4a8_e2m1_e4m3` | `mxf8f6f4.block_scale` (`5, 2/0, UE8M0, 0`) + TMA `16U4_ALIGN16B` (`SWIZZLE_128B`) | **`0/65,536`** FP32 & **`0/196,608`** BF16 diffs vs FP64; offline MSE-optimal `UE8M0` beats `NVFP4` & `NVINT4+H16` | **`9,560 Gelem/s`** TMA (`1.427×`); `1.30–1.34×` cold-HBM decode; **`2.463 PF`** prefill (`+13.4%` w/ `A_COLLECTOR`) @ `-50%` VRAM | **`af=5` = `E2M1`** inside `UTCQMMA`; `expect_tx = 8,192` (GMEM bytes); use `quantize_w4a8_e2m1_mse_block32` (no Hadamard on `E2M1`) |

- **`tcgen05.mma.sp` `idesc` bit-2 (`0x4`) silent-dense trap and 2:4 sparse metadata crossbar:**
  bit 2 (`0x4`, `sparsity_enable`) **must** be `1` whenever issuing `tcgen05.mma.sp`. Clearing bit 2
  to `0` does **not** trap on `sm_103a` silicon — hardware silently ignores the sparsity metadata
  and executes dense `(0, 1)`. Both `tcgen05_formats.py` (`validate_tcgen05_sparse_idesc`,
  `make_tcgen05_sparse_idesc`) and `tcgen05_formats.cuh` (`is_valid_tcgen05_sparse_idesc`,
  `validate_tcgen05_sparse_idesc_ct`, `assert_tcgen05_sparse_idesc`,
  `make_tcgen05_sparse_block_scale_idesc`) enforce bit 2 fail-closed. Across Blackwell 2:4 sparse
  Tensor Cores, **`OMMA.SF.SP`** (NVFP4 pair-wise 2:4) matches **`HMMA.SP`** (BF16) and
  **`QMMA.SP`** (FP8) identically across all **`16/16`** metadata nibbles, including **`(1,1)`**
  (`meta=0x5`) and **`(2,2)`** (`meta=0xA`) pair-wise broadcast (`(2,1)` at `meta=0x6`, slot 0
  clamping `3→2`, slot 1 clamping `0→1`).
- **Cross-architecture RLVR determinism (`sm_103a` == `sm_120a`, `det_rlvr_gemm.cuh`):**
  Across `7,168` adversarial `K=192` cancellation vectors (`BF16`, `MXFP8`, `MX-E3M4`, `W4A8`,
  `NVFP4`, `MXFP4`) and `768` SFU probes (`ex2.approx.ftz`, `rsqrt.approx.ftz`, `expf`), B300
  `tcgen05` (`1-CTA SS`, `1-CTA TS`, `2-CTA SS`, `.WS`, and `A_COLLECTOR`) matches SM120
  (`HMMA`/`QMMA.SF`/`OMMA.SF`) with **`0` ULP** (`0 / 524,288` logit diffs across a 6-layer GQA +
  SwiGLU Transformer, `KL = 0.000000`, batch-invariant across `B ∈ {1, 4, 16}`). Two mechanisms
  break parity: stock `cuBLASLt` Split-K (`100%` logit mismatch, `2.34–6.25%` Top-1 flips at
  decode batches) and B300 `UTCOMMA` `k_size=1` (`K=96`, which shifts FP32 `RTZ` rounding and
  diverges on **`19.92%` / `204/1,024`**, `max_ulp=16`, of varying-scale `MXFP4` vectors).
  `validate_rlvr_cross_arch_determinism()` enforces `split_k == 1` and `k_size == 0` fail-closed.
- **Hardware A-Collector (`.collector::a`), zero-SMEM `TS` mode, `2-CTA` `LDS.128` cliff, and `setmaxnreg` phase-morphing:**
  - **A-Collector (`.A_KEEP` / `.A_REUSE`):** single-slot untagged `128×32B` latch (`N_reuse = 256`
    cached across BF16/MXFP8/NVFP4), flushed immediately by `tcgen05.commit` (`UTCBAR`) or idle
    queue drain (`Δt_issue > T_MMA ∈ {32, 64, 128} cy`). In verified `8192×12288×8192` TMA GEMMs
    (`NT=3`, `0` bit diffs), delivers **`+7.66%`** dense BF16 (`-6.6%` energy) and **`+5.62%`**
    MXFP8 with concurrent `LDS.128` (`-11.4%` energy), stacking to **`+27.2%–+29.1%`** with Port-B
    sparsity.
  - **Zero-SMEM `TS` mode & `2-CTA` `LDS.128` cliff:** `TS` mode (`A` in TMEM) matches `SS`
    throughput (`+0.00%` MMA slowdown under 3-way TMEM concurrency: `1,201.5 B/cy/SM` `LDTM` +
    `142.3 B/cy/SM` `STTM`), freeing `32–64 KB` SMEM for **`+18.19%`** cold-HBM3e fused 2-layer
    BF16 MLPs (`1→2` TMA stages) and **`+9.22%–+11.43%`** warm multi-slice MLPs (`0` bit diffs).
    Under `cta_group::2` (`2-CTA`), **both** Leader and Follower SMs incur a symmetric **`2.13×`**
    `LDS.128` SMEM read cliff (`STS.128`, `LDTM`, and `MUFU` remain uncontended).
  - **Dynamic `setmaxnreg` & `LDL`/`STL` L1 cliff:** `232 ↔ 40` register handoff costs **`122.3 cy`**
    (`~60 ns`) on B300 and **`124.3 cy`** (`~43 ns`) on SM120. Under heavy SMEM (`228 KB` B300 /
    `64–96 KB` SMEM SM120), spilling past `~56` regs/thread triggers a **`5.04×`** (`47.8 → 241.1 cy`,
    B300) / **`3.25×`** (SM120) L1→L2 cliff. Keeping warpgroups in disjoint non-reconverging CFGs
    synchronized via named `bar.sync` avoids the `ptxas` `min(inc, dec)` CFG-merge spill trap
    (`0` `LDL`/`STL`, **`2.41×`** B300 / **`3.22×`** SM120 persistent megakernel speedup).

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
- **B300 `TMA 2D GATHER4` RD13 policy (`mla_tma_gather4_512b_sm103a.cuh`):** **`32 B` & `64 B`** use
  **`CU_TENSOR_MAP_L2_PROMOTION_L2_64B`** (`32 B`: `1,589.4 GB/s`, `-178.9 W / -22.36% pJ/B`; **`64 B`:
  `3,178.8 GB/s, 237.63 pJ/B` — `#1` on B300!**); **`128 B`** uses **`L2_NONE`** (`6,236.0 GB/s` Cold-HBM3e,
  `15,503.3 GB/s` batched L2; **forbids `L2_256B`'s `-24.07%` cliff!**); `>= 256 B` (`512 B` MLA latent rows)
  hits `7,080.9 GB/s / 148.58 pJ/B` with `GATHER4_NONE` (`L2_256B` strictly gated to `>= 256 B`).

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
- **256-bit streaming HBM3e loads and `>= 4 KB` KV block sizing:** `LDG.256 .cs` sustains
  **`7,338 GB/s`** vs **`6,215 GB/s`** for `LDG.128` (**`+18.1%`** on B300 HBM3e); streaming
  kernels should prefer `LDG.E.256` or TMA (`UTMALDG`) over `LDG.E.128`-only inner loops. For
  paged KV-cache layouts on B300, enforce **`>= 4 KB` contiguous KV blocks**: `1 KB` blocks drop
  HBM3e bandwidth by **`-29%`** to **`4,440 GB/s`**.
- **Dual-die `1 KiB` L2 homing, symmetric NV-HBI bandwidth, 50/50 striping, and green-context limits:**
  L2 homing operates at strict **`1 KiB` single-die zero-replication** granularity (no cross-die L2
  line duplication). Equal-block-count probing (`N = 512, 1024, 2048` 1-KiB blocks, `4 CTAs/SM`,
  median of 3 runs via `%globaltimer`) confirms symmetric local die bandwidth (`70.6` vs
  `71.1 GB/s/SM`), **`4.97–5.43 TB/s`** unidirectional NV-HBI (`97–102%` of local die bandwidth —
  NV-HBI is not a bandwidth cliff; single-die L2 fan-in at `~10.5 TB/s` is the bottleneck), and a
  **`+65–70%`** single-die boost when striping 50/50 across both dies (`5.1 → 8.6 TB/s` Die 0,
  `5.4 → 8.9 TB/s` Die 1; **`16.37 TB/s`** full-chip L2 across 148 SMs vs `~10.5 TB/s` single-die
  L2 slice ceiling). `cuGreenCtxCreate` fails to isolate dies or cross-partition L2/HBM3e contention
  across all three `cuDevSmResourceSplitByCount` flags (`0x0`, `0x1`, `0x2`).
- **HBM3e power under `COMP_GENERIC=1`:** Tier-0 compressible streams
  (`CU_MEM_ALLOCATION_COMP_GENERIC = 1`) drop HBM3e memory power from **`233.6 W → 47.3 W`**
  (**`4.94×`**, **`-186.3 W`**).

## 5. `1100 W` power-wall ratios (`NVFP4`/`NVINT4`) and opt-in thermodynamic BF16 rounding

Measured apples-to-apples at B300's `1100 W` TDP (`100 ms` NVML polling, steady-state median):

- **Full HBM-backed `cuBLASLt 8192³` (8-copy L2 rotation = `1.6–3.0 GiB`, Box-Muller Gaussian, 3 interleaved rounds):**

| config (`cuBLASLt 8192³`, 8-copy HBM) | median `SM MHz` | median `Real TF` | ratio / `% vs BF16` |
|---|---:|---:|---:|
| `BF16 full` | `1177 MHz` | **`1,367.8 TF`** | `1.000× (+0.00%)` |
| `W-ONLY BF13` (`zbits=3`, overflow-safe RNE) | `1260 MHz` | **`1,469.2 TF`** | **`+7.41%`** |
| `W-ONLY BF12` (`zbits=4`, overflow-safe RNE) | `1275 MHz` | **`1,502.5 TF`** | **`+9.85%`** |
| `BF13 A+W` (`zbits=3`, overflow-safe RNE) | `1305 MHz` | **`1,510.7 TF`** | **`+10.45%`** |
| `BF12 A+W` (`zbits=4`, overflow-safe RNE) | `1327 MHz` | **`1,562.3 TF`** | **`+14.22%`** |
| `FP8 E4M3` | `1125 MHz` | **`2,609.8 TF`** | **`1.91×`** |
| `NVFP4 E2M1` (`VEC16_UE4M3`) | `1327 MHz` | **`6,673.4 TF`** | **`4.88×`** (`2.56×` vs FP8) |

- **SMEM-only `k_tc1100` (`M128xN256`, real random data at `1100 W`, all formats in the same harness):**
  `BF16` **`1.872 PF`** (`1.71 PF/kW`) → `MXFP8` **`3.667 PF`** (`1.96×`, `3.38 PF/kW`) → `NVFP4`
  **`8.801 PF`** (`4.70×` vs BF16, `2.40×` vs MXFP8, `8.07 PF/kW`) → `NVINT4` **`8.852 PF`**
  (**`4.73×`** vs BF16, **`2.41×`** vs MXFP8, `8.17 PF/kW`) → `2:4 SP NVFP4` / `2:4 SP NVINT4`
  **`14.614 PF`** (`7.81×` vs BF16, **`98.8%`** of constant-data peak `14.776 PF`, `13.38–13.49 PF/kW`).
- **Opt-in thermodynamic BF16 weight rounding (`tools/sm103a_thermo_bf16.py` + `tools/test_thermo_bf16.py`):**
  Default OFF (`VLLM_MOET_THERMO_BF16_ZBITS=0`, 100% inert). Rounds the lowest `zbits` mantissa bits
  of eligible 2D BF16 `nn.Linear` weights via exact overflow-safe IEEE-754 RNE (`65,536/65,536`
  `uint16` bit patterns verified, zero `±Inf` overflow, exact CPU==GPU parity). Intended **strictly
  for sustained compute-bound dense BF16 prefill or training** under a power ceiling: yields
  **`+7.41% / +9.85%`** (`W-ONLY BF13 / BF12`) on B300 `cuBLASLt`, **`+4.56% / +5.52%`** on SM120
  4-copy `cuBLASLt` at `400 W` (`265.62 → 277.72 / 280.27 TF`), and **`+3.29% / +4.47%`** end-to-end
  on dense 8B-scale Transformer prefill (`B=16, S=1024`, RMSNorm + GQA SDPA + SwiGLU, `5/5`
  interleaved wins at `400 W`, `-0.03% / -0.23%` ΔPPL over `17,374` tokens). Offers **`~0%` gain**
  on memory-bound decode or EXL3/NVFP4 lines (where `tools/sm120_zplane/` provides bit-exact BF16
  speedup; hybrid linear-attention models with non-GEMM bottlenecks cap E2E gain to `+0.52–0.55%`).
- **Opt-in Port-Aware GEMM orientation (`tools/sm103a_port_aware_gemm.py` + `tools/test_port_aware_gemm.py`):**
  Default OFF (`VLLM_MOET_PORT_AWARE_GEMM=0`, 100% inert). Implements the Bit-Transition Entropy
  and Shape-Dependent Port Orientation Law for `tcgen05` Port-B streaming asymmetry (`+25.4%` BF16
  / `+36.1%` MXFP8 when Port B is frozen vs `+1.2–4.2%` Port A): swaps `w_bf12`/`w_bf13`
  (`+3.4–4.8%`) and unstructured 35–50%-zero BF16 (`swiglu_pruned` / `bernoulli_50z`, `+4.2–4.7%`
  exponent-toggle anomaly) onto Port A while keeping `relu2_90z` and structured `2:4` on Port B
  (`+5.4–10.2%`); swaps BF16 backward `dW` (`+8.2–9.5%`, zero transpose cost in AdamW); handles
  B300 `cuBLASLt` NVFP4's shape-dependent polarity flip (`M <= N` swap `+9.7–16.4%`, `M > N`
  standard `+12.9%`) with a net-gain standalone transpose guard; warns on tall-K FP8 double-cold
  shapes; and keeps `standard` (`B_lt` hot port) across all formats on `sm_120a`.
- **Opt-in Power-Pace Interleaving (`tools/sm103a_power_pace.py` + `tools/test_power_pace.py`):**
  Default OFF (`VLLM_MOET_POWER_PACE=0`, 100% inert). Encodes silicon-measured hardware governor
  models (`sm_103a`: `50 ms` BF16/MXFP8 and `60 ms` NVFP4 smooth turbo window, `τ_rec ≈ 42 ms`,
  recharges during active HBM3e reads at `~640 W`; `sm_120a`: `58 ms` turbo window before a `-51%`
  `1,168 MHz` PID undershoot, `τ_rec ≈ 22 ms` idle, blocked during `374 W` GDDR7 reads). Fails
  closed when `ΔP < 50 W` or when memory reads cannot recharge the integrator, rejects concurrent
  `GEMM || HBM` 2-stream overlap under power cap (`+24–33%` wall-clock and `+26–27%` energy
  regression), and partitions bursts below `turbo_window_ms` for wall-clock (`-5.8–7.7%` vs
  contiguous, `-24.6–28.9%` vs concurrent) or energy (`~28 ms`, `-11.1%` energy/tok).

## 6. GPC clock domains, Copy Engine L2 physics, scheduling & sleep silicon

- **NVML-invisible `15/16` (`-6.25%`) per-GPC Tensor-Core clock-stretcher (`b300_greenctx_gpc.py`):**
  Every `tcgen05` MMA (`UTCHMMA`, `UTCQMMA`, `UTCOMMA`, `UTCOMMA.sp`) and legacy FP `HMMA` (even on
  all-zero operands) drops all 12–20 SMs inside its physical GPC from `2032.5 MHz` to exact
  **`1905.0 MHz`** (`15/16`), while NVML still reports `2032 MHz` (`IMMA` and `DMMA` bypass).
  148-SM B300 partitions cleanly into 8 GPCs (Die 0: GPC 1 [18], GPC 2 [18], GPC 6 [20], GPC 7 [20]
  = 76 SMs; Die 1: GPC 0 [12], GPC 3 [20], GPC 4 [20], GPC 5 [20] = 72 SMs). Under
  `cuDevSmResourceSplitByCount` with `CU_DEV_SM_RESOURCE_SPLIT_MAX_POTENTIAL_CLUSTER_SIZE` (`0x2`),
  only **`40+108`** (`G5+G6`) and **`96+52`** (`G5+G6+G7+G1+G2`) achieve **`0/8` fractured GPCs**
  (`+0.00%` sibling leakage); `flags=0` and all other 8-aligned splits fracture GPCs and leak
  `+3.24%..+6.63%` wall-clock damage into co-resident non-TC Green Contexts.
- **Copy Engine L2 fate, `TMA || CE` parity and `0.0 µs` VMM TLB shootdown:**
  - `CE H2D/D2H` preserve **`100%`** of hot L2 (`6.55 TB/s`, `0%` eviction), whereas on-device
    `CE D2D` and `CE Memset` (`cuMemsetD32Async`) evict **`100%`** of hot L2 and inflate cold-DRAM
    pointer latency by **`1.97×`** on B300 HBM3e (`418.7 → 825.4 ns`) and **`7.07×`** on SM120
    GDDR7 (`296.0 → 2,093.6 ns`). Use a streaming L2-bypass SM store kernel instead of
    `cuMemsetD32Async` when scrubbing slabs beside hot weights.
  - `TMA || CE D2D` achieves **`50:50`** Little's-Law parity (`3,548 || 3,549 GB/s` B300; `918 ||
    918 GB/s` SM120) once in-flight TMA reaches **`>= 96 KB/SM`**.
  - CUDA VMM `cuMemMap` is `0.5 µs` userspace bookkeeping while `cuMemUnmap`/`cuMemSetAccess` scale
    `O(N_handles)` (`75.4×` B300 / `102.0×` SM120 for `128×2 MiB` vs `1×256 MiB`), yet Blackwell's
    MMU executes fine-grained invalidation with **`0.0 µs` live-kernel stall** even on interleaved
    `2 MiB` neighbors inside the same `1 GiB` PDE. Guard `atomicAdd_system` on `nativeAtomic=1`
    (otherwise silent data loss).
- **Centralized Die-A CLC arbiter, `NANOSLEEP.SYNCS` watchdog, `BAR.SYNC.DEFER_BLOCKING` & PDL hoisting:**
  - B300 hosts a single centralized CLC arbiter (`UGETNEXTWORKID`: bit 72 = `0` `SELFCAST`, `1`
    `BROADCAST`) on Die A (`+184–191 cyc` NV-HBI tax on 72 Die-B SMs; `+7.5%/SM` at `1 µs` tiles,
    `<= 0.2%` at `>= 20 µs` tiles) providing **`24.6 µs`** full-chip preemption (`~1,000×` faster
    than atomic persistent grids).
  - B300 `NANOSLEEP.SYNCS` uses a hardwired **`7,837`-cycle** SM-clock watchdog (`0.00%` cycle
    drift across clock swings, ignoring hint `0..10M`), vs SM120's `1.049 ms` `%globaltimer` cap;
    hardware warp-sleeping boosts power-capped throughput by `+1.17%..+1.44%` (B300) /
    `+7.33%..+14.86%` (SM120).
  - **`BAR.SYNC.DEFER_BLOCKING` (`0x31d`) slip-past:** coupled-pipe instructions (`CS2R`, `CS2UR`,
    `IADD3`, even `64×` chained `FFMA`) execute before barrier release (`−50,048 ns` timer skew);
    blocking occurs only at `mio_pipe` (`MEMBAR.CTA`, `LDS`/`STS`) or `cbu_pipe` (`BRA`, `NANOSLEEP`).
  - **PDL `const __restrict__` `LDG.E.CONSTANT` hoisting trap:** never pass a predecessor-written
    dynamic buffer as `const T* __restrict__` (or load via `__ldg` / `ld.global.nc`) in a PDL
    kernel — `ptxas` emits `LDG.E.*.CONSTANT` and hoists loads above `ACQBULK`
    (`griddepcontrol.wait`), causing silent stale-data corruption (`max_err = 0.595–0.986` cold L2).
- **Stripped FP64/INT8 engines, `12.05 cyc` `tcgen05.shift`, `4 cyc` `FHADD` & single-op `MUFU.TANH`:**
  - Shipping cuBLAS 13.6 INT8-backed Fixed-Point Ozaki FP64 drops to **`2.26–2.52 TF`** on B300 vs
    **`14.60–16.34 TF`** on SM120 (`5.80×–7.24×`), because `UTCIMMA` (`hi[8]=1`) is fused off
    (`rc=715`) and `IMMA.16832.S8` runs at `1/4` rate (`65.14 cyc/SMSP`); stripping `ptxas`'s `52×`
    `UIADD3` sled jumps 1-warp `DMMA.8x8x4` `3.03×` (`445.8 → 147.3 cyc`, SM floor `146.05 cyc`).
  - Clean `elect.sync` `tcgen05.shift` (`UTCSHIFT.DOWN`) runs in **`12.05 cyc`** (`3.71×`, `102 TB/s`);
    `FHADD.BF16` has `4 cyc` latency (`1.20–1.25×` B300 SMEM reduce); `MUFU` is `18/18` bit-exact
    between B300 and SM120.
  - B300 halves L1→TMU read bus (`128 → 64 B/cy/SM`, `0.50×` `TLD`/`TEX.Point`/`TLD4`, `1.00×`
    `TEX.Linear`); `tcgen05 || TEX` nests at `99.98%` (`η = 1.9998`) on 1 SM but drops `-107 MHz`
    (`-7.5%` BF16 PF/s) at `1100 W`. For SiLU/GELU, single-instruction **`MUFU.TANH`**
    (`tanh.approx.f32`, `15.99 op/cy` on both dies) beats 2-MUFU `EX2+RCP` by **`1.33×–1.73×`**
    and beats hybrid TEX-LUTs everywhere.

## 7. Frontend I$/UDP/URF/BSSY, `L2::64B` power, `LDG.E.NA` rescue, deep TMA & `7/8` `STS.128`

| subsystem | measured B300 (`sm_103a`) vs SM120 (`sm_120a`) silicon law | kernel-design rule |
|---|---|---|
| **I$ hierarchy** | B300: `5 KB` L0 / **`32 KB/TPC` halved L1** (`2.46×` W=1 @ `48 KB`, `6.0 B/cy` L1.5) vs SM120 `4 KB / 64 KB`; both share `128 KB/GPC` L1.5 | Keep low-occupancy (`W<=8`) warp-spec roles and branchy (`W<=16`) loops `<= 32 KB` on B300 (`<=1.4%` impact on straight-line Flash loops). |
| **UDP / URF / `LDCU` / `BSSY`** | B300 halves UDP ALU (`0.50/cy`, `UMOV=1.00/cy`, free 1:1 `FFMA2` shadow); both chips share a single **`128-bit` aligned quad URF port (`UR[4k:4k+3]`, `UR >> 2`, `cyc = max(II_ALU, \|{UR_i >> 2}\|)`)**; `R2UR` ignores `W0/B0` (`8c/10c` fixed); `4 KB` `LDCU` (`10c`); `16` HW `BSSY` (`B0..B15`) | Co-locate simultaneously-read URs in one `128-bit` quad `UR[4k:4k+3]`; use explicit `S08`/`S10` after `R2UR`; keep hot `__constant__` tables `<= 4 KB` (`LDCU`) and uniform; keep vector accumulators with `brx.idx` (`78.8c` `BRXU`). |
| **`L2::64B` sparse power & `L2::256B` cliff** | B300 `L2::NONE` silently fetches `128 B`; explicit **`L2::64B`** (`LDG.E.LTC64B`) saves **`-112.6..-153.6 W` GPU / `-59.1..-79.0 W` HBM3e** (`+2.0%` BW on 4 GiB BF16 EmbeddingBag); `L2::256B` collapses sparse BW `-33..-37%` (`2.64×` `mJ/GB`, `0%` seq gain) | Emit `L2::64B` on B300 `<= 64 B` sparse gathers (`L2::NONE` = `32 B` on SM120); never use `L2::256B` on sparse gathers. |
| **L1D/L2 replacement & `LDG.E.NA` rescue** | Scan-resistant 1-bit SLRU L1D + 16-way pure LRU L2; hardwired `1/16`-way `.EL` floor even at `P=0` (`64 MiB` jumps to `9/16 = 71.16 MiB` on B300); bare `LDG.E.NA.128` omits `.ENL2` and demotes L2 to `1/16`-way `.EF` (`49–60%` retention) | Attach `createpolicy.fractional.L2::evict_normal` (`desc[0x16f00000_00000000]`) or `L2::evict_last` (`0x14f`) to `L1::no_allocate.v4` on reused KV gathers, or upgrade to `.v8` (`LDG.E.NA.ENL2.256`). |
| **Deep TMA (`OOB`, `UTMAPF`, atomics, swizzle)** | `100%` OOB bypasses DRAM at `28.3 TB/s` (`0x7ff7` NaN-fill); inverted X-OOB `L2_PROMOTION` (**B300 `L2_64B +30%`**, **SM120 `L2_NONE 2.18×`**); B300 `UTMAPF` warms home-die L2 only (`192 KiB` queue); B300 L2 atomics wipe `COMP_GENERIC=1` (SM120 `AND 0` creates `3.40–3.76×` compression); FP32 `UTMAREDG` is `NOFTZ` (`MIN` traps `rc=715`); `0.500×` `1 row/tick` cliff `< 64 B` | Set `L2_64B` (B300) / `L2_NONE` (SM120) on partial X-OOB TMA; keep inner box `>= 64 B`; enforce mirror swizzles (`ATOM_32B_FLIP_8B` Load/Prefetch only, `ATOM_64B` Store/Reduce/Prefetch only — traps `CUDA 715` otherwise). |
| **B300 `7/8` `STS.128`, quad coalescer, `192 KB` TMA BDP & `yield=0`** | B300 caps `STS.128`/`STSM.x4` at **`7/8` (`112.0 B/cy/SM`)** even ELF-patched; `4`-lane quad (`<=2` uniq) coalescer hits `255.4 B/cy`; `192 KB/SM` (`12×16 KB`) L2-hot TMA hits **`31.66 TB/s`**; SM120 `hi[45]` `yield=1→0` on `FFMA` lifts `FFMA\|\|SHFL` `η: 1.00→1.86/1.92` (`-45.9..-47.8%`); B300 `max.s32` uses `CREDUX` (`17.98c`) vs `REDUX.SUM` (`44.10c`) | Split B300 `STS.128`/`STSM.x4` epilogues into **`2× STS.64` / `2× STSM.x2`** (`+13.93%..+15.67%`, `0%` SM120 delta); keep L2-hot TMA `>= 192 KB/SM`; apply `yield=0` only to SM120 `FFMA\|\|SHFL` (never B300 `FFMA2`). |

## 8. RD7 (`#024–#027`) RF/RFC coherency, async proxy fences, scheduling & TDP-wall energy laws

| topic | verified B300 (`sm_103a`) vs SM120 (`sm_120a`) silicon law | kernel & serving rule |
|---|---|---|
| **Zero-write-snoop RFC & `MOV` flip (`#024`)** | 6-entry `(3×2)` RFC has **zero write-snooping across ALL pipes** (including self-overwrite `Rd, Rd.reuse`): returns stale values at `S >= 6` (`hi[45]=1`) unless read-evicted on `(p, R%2)` or flushed via `hi[45]=0` (`Y`). Standalone `MOV` flips pipes: B300 INT32 (`MOV→FFMA=5c`, `MOV→IADD3=4c`) vs SM120 FP32 (`4c`/`5c`). | Audit `.reuse` schedules against cross-insn and self-overwrites; enforce `S05` on B300 `MOV→FFMA`; avoid naive `h0→h1` (`Y=0→1`) on `LDS.128`-backed `FFMA2` loops (`-3.7%` regression; prefer `FFMA2_R_R_UR_R`). |
| **128b URF quads & `IMAD.WIDE` (`#024`)** | Single **`128-bit` aligned quad URF port `UR[4k:4k+3]` (`UR >> 2`)**: `cyc = max(II_ALU, \|{UR_i >> 2}\|)` (no banking, no `.reuse`, upgrading `#020` `64b`-pair prose). `IMAD.WIDE.U32` same-parity `EE`/`OO` (`src0%2 == src1%2`) pays `+25%` (`5c` vs `4c`) with zero `src0/1 == src2_pair` deduplication. | Pack co-read `UR`s inside one `UR[4k:4k+3]` quad; pair opposite-parity (`EO`/`OE`) `IMAD.WIDE` multipliers or warm `.reuse` with `hi[45]=1`. |
| **Async proxy fences, `STTM` & atomics (`#025`)** | `MEMBAR.{ALL,SC}.CTA` fails live (`3.8–26.1%` `UTMASTG`, `7.3–8.6%` `UTCHMMA`); only `FENCE.VIEW.ASYNC.S` drains MIO→async. Stripping `tcgen05.fence::before_thread_sync` (`NOP`) lets `ptxas 13.3` hoist `SYNCS.ARRIVE` above `STTM`. `fence.proxy.alias` emits `MEMBAR.SC.SYS+CCTL.IVALL` (`1,643c`/`800c`, `3.8×` L1D wipe). | Emit `fence.proxy.async.shared::cta` + `tcgen05.fence::{before,after}_thread_sync` with `::: "memory"`; ban `fence.proxy.alias`; poll with `ld.relaxed.gpu` (`0 CCTL.IVALL` for `__ldcg` payloads, `1.40×` / `3.57×` w/ `REDG`); use FIFO Ticket Locks (`1.00×` fairness, never `atomicCAS + nanosleep`). |
| **Workqueues, clusters, GreenCtx & TMEM CILP (`#026`)** | `CUDA_DEVICE_MAX_CONNECTIONS` sizes the shared HW workqueue pool (`K>=C` event waits HoL-stall `prio=-5`). B300 cluster Wave-1 ceilings: **`cl=4 <= 132`** (`16` stranded, `2.00×` @ `136`), **`cl=8 <= 120`**. B300 40-SM Decode: `0x2` for compute vs 5-GPC `DEFAULT (0x0)` (`+1.9–6.7%`) for memory Decode. `512`-col TMEM CILP takes **`524.7 µs`** (`-11.5%` quantum theft). | Export **`CUDA_DEVICE_MAX_CONNECTIONS=32`** for multi-stream serving; cap B300 clusters to `cl=4 <= 132` / `cl=8 <= 120`; cap co-scheduled `occ>1` victims to `1 CTA/SM` (`4.88×→1.00×`); **ban multi-process TMEM CILP time-slicing**; on SM120 reject `MPS 25%/74%` (`46/138` SM cliffs) and pick along `MPS 26%+75%` vs `GreenCtx 48+140`. |
| **TDP-wall `UDP` offload, shadow `FFMA` & NV-HBI (`#027`)** | Under TDP: **`UDP` (`UIMAD`/`UIADD3`)** offload gains **`+3.96%`** B300 (`0% Δcyc`) / **`+4.82–8.00%`** SM120 (`+11–21%` cyc); shadow `FFMA` in `tcgen05` steals **`-9.03%`** (`-162.4 TF`). Cross-die B300 `STG` pays **`+39.78 pJ/B` dyn (`+99 W`, `1.72×` BW drop)**, while clean RO `<= 32 MiB/die` replicates free into peer-L2 (`+0.48 pJ/B`). | Move uniform loop/address math to `UDP`; keep shadow compute off `FFMA` (B300) and `MUFU.TANH` (SM120 `-21.7%`); keep dirty `STG` writes **die-local** while streaming clean RO weights `<= 32 MiB/die` via peer-L2 shadow cache; prefer `MUFU.TANH`, `CREDUX.MAX.F32` (`2.58×`, `-55% pJ`), `2×STS.64` (`+8.5%`), `HFMA2.BF16`. |

## 9. Toolkit & scheduler guardrails

- **SASS auditor:** `python3 tools/k3_b300/sm103a_microarch/sass_audit_sm103a.py <file.sass|bin> [--json] [--strict] [--rlvr-deterministic]`
  parses both `cubit --frozen` SASS and `cuobjdump -sass` (decoding Blackwell 64-bit upper control
  words for exact `S`/`Y`/`SB0..SB5` barriers and `bits[124:122]` `sched_mark`) and audits all 61
  numbered laws (67 distinct detectors) across RD1–RD14, including RD10–RD13 P0 gates
  `BAR_DEFER_BLOCKING_STALL_LT8`, `CCTL_RML2_DIRTY_DISCARD`, `UMEMSETS_NON_URZ_TRAP715`,
  `UMEMSETS_MISSING_FENCE_VIEW`, `UTCCP_LDTM_RAW`, `TWO_CTA_SB_WAR`, `TWO_CTA_MULTIWARP_ALLOC`,
  `B300_BRA_STALL_LT4`, `SB_CAPACITY_OVERFLOW_54`, `MUFU_PACKED_NON_EX2_TRAP715`, `CS2R64_STALL_LT6`,
  `B300_CS2UR_ABSENT_TRAP`, `BAR0_PARTIAL_COUNT_TRAP715`, `USETMAXREG_UNGATED_SPIN`,
  `THREE_WG_CTAPOOL_504_CAP`, `TMA_SMEM_ALIGN_128B_TRAP716`, `TMA_SWIZZLE_0X080_PHASE_TRAP`,
  `TMA_MBAR_EXPECT_TX_20BIT_TRAP719`, `TMA_UTMASTG_NEG_COORD_TRAP715`, and RD14 P0/P1 gates
  `BAR_DEFER_ARM_D6`, `BAR_EXEMPT_PENDING_CLOBBER`, `ASYNC_PROXY_DUAL_EXEMPT`,
  `SB_FIRST_N_53_CROSS_BARRIER_FREEZE`, `SUST_TO_TLD_STALE_L1`, `P0_CARRY_IADD3_IMAD_X_S05`,
  `IMAD_HI_ODD_RC_TRAP715`, `IMAD_WIDE_RDHI_S04`, `UDP_BITOPS_OFFLOAD_ADVISORY`, and
  `DFMA_PADDED_STATIC_NOP_ADVISORY`.
- **Opt-in GreenCtx GPC, cluster/MPS, `L2::64B`/TMA, Copy Engine & cuBLAS policy helper (`tools/k3_b300/b300_greenctx_gpc.py`):**
  Default OFF (`VLLM_MOET_B300_GREENCTX_SPLIT` unset). Exposes the 148-SM 8-GPC clock-domain map,
  11-domain B300 & 12-domain SM120 cluster capacity (`max_active_clusters_for_domains`),
  workload-aware `validate_b300_greenctx_split` / `select_b300_zero_leak_split`,
  `validate_b300_cluster_grid`, `validate_sm120_mps_pct`, `classify_ce_l2_impact`,
  `quantize_b300_l2_persist_ways`, `recommend_ldg_l2_hint`, `recommend_tma_l2_promotion`,
  `validate_tma_swizzle_direction`, `validate_tma_swizzle_alignment` (`0x080` period guard),
  `validate_mbar_expect_tx` (`< 2^20`), `validate_tma_gather4_descriptor`,
  `compute_b300_w128_footprint`, RD12 NCCL 2.30.7 PCIe Gen5 helpers
  `validate_sm120_nccl_pcie_env` / `recommend_sm120_nccl_pcie_env`, and RD14 helpers
  `recommend_memcpy_batch_policy`, `validate_lazy_module_loading_for_memop`,
  `validate_b300_cublas_version`, and `describe_fp4_mma_portability` (unit-tested in
  `tools/k3_b300/test_b300_greenctx_gpc.py`).
- **`cubit` Q11 scheduler anti-pairing (`tools/k3_b300/warpspec_tcgen05_kda/q11_cubit_sched.py`):**
  Mode B preserves `Q11_FFMA2_ANTIPAIR_MIN_STALL = 2` on any `d=1` `FFMA2/FMUL2/FADD2 ×
  {IMAD, HFMA2, HMUL2, HADD2}` pair, and Mode A provides `check_sm103a_ffma2_antipair_budget()` and
  opt-in `verify_mode_a_frozen_sass(..., reject_ffma2_antipair=True)`.

## 10. RD10–RD12 certified B300 & SM120 silicon laws

| area | verified B300 (`sm_103a`) & SM120 (`sm_120a`) silicon law | engineering rule |
|---|---|---|
| **P0 `CCTL.E.RML2` & `UMEMSETS`** | `CCTL.E.RML2` (`discard.global.L2`) silently discards `100%` of dirty L2 lines across all dirty modes. `UMEMSETS.64` traps `715` on any non-`URZ` fill operand (`UR=0` included) and needs `FENCE.VIEW.ASYNC.S`. | Guard `discard_l2` with `tl.minimum(i, n_lines-1)` + `128 B` alignment/size/contig checks; emit `UMEMSETS` strictly with `URZ` + `fence.proxy.async.shared::cta`. |
| **P0 `BAR.SYNC`, `BRA`, `SBx`, `UTCCP`, `2CTA`** | B300 `BAR.SYNC.DEFER_BLOCKING [Y:S01] + MEMBAR.SC.CTA` bypasses `8,101c` (`>= S08` required); `BRA [S01..S03]` triggers wrong-path fetch (`+3c`, `+141%` `pJ_dyn`); `SB0..SB5` cap at `54` ops; `UTCCP→LDTM` needs `UTCBAR`; `2CTA` needs multicast `UTCBAR` + `@UPx` alloc. | Enforce `BAR.SYNC.DEFER_BLOCKING >= S08`, `BRA >= S04`, `SBx <= 54` (`W4/W5` striping), `UTCBAR` before `LDTM`/SMEM reuse, and single-warp `UTCATOMSWS.2CTA`. |
| **Clusters, VMM & GreenCtx** | B300 11 domains `[18×4,2,2\|20×3,10,2]` (`SM 142..147` dead `C>=3`); `relinquish_alloc_permit` unlocks `floor(512/NCOLS)` up to `16/8 CTAs/SM`; `UCGABAR.relaxed` saves `-264.1c` (`3.26×`). SM120 `10×16+2×14` caps clustered CTAs at `2/SM` even `C=1`. | Omit `clusterDim=(1,1,1)` on SM120; coalesce B300 paged VMM pools `>= 32 MiB` (`<= 512 GiB/Die` VA); forbid CDP2 in GreenCtx and sync `DevGraph TailLaunch` via `cudaStreamSynchronize`. |
| **SMEM, `STSM.x2`, `ATOMS` & TMA halves** | B300 `STS.128`/`STSM.x4` (`7/8`, `Q_hw=14`) cured by `STSM.x2` (`-5.63% pJ/B`) / `STS.64` (`-4.68%`, `+14.28%` BW) or `1:1 LDS+STS`. `ATOMS.CAST.SPIN[.64]` hits `96–3,433c`; `ATOMS.POPC.INC.32 RZ` hits `1.001c`/`2.00c`. Async TMA splits at `bit 17 / 128 KiB` (B300) vs `bit 16 / 64 KiB` (SM120). | Use `uint32_t` SMEM counters (`ATOMS.POPC.INC.32`) or `SHFL+ELECT` for F32; split concurrent same-dir TMA & warp SMEM across `0x20000` (B300) / `0x10000` (SM120); avoid odd `15×2^17` B300 strides. |
| **URF, `CREDUX`, L2, MPS & PCIe NCCL** | URF quad law: `T_SM120=max(1,#q)`, `T_B300=max(2,#q)`; B300 `CREDUX` `8c UR/10c R` (`8.13× pJ_dyn`); B300 Dyn MPS `sum<=90%` (`80/10` `0` UVM freezes); SM120 `L2::128B` regresses `-17..-24%` on sparse MoE gathers. | On 4×SM120 PCIe Gen5 NCCL 2.30.7, use `NCCL_P2P_READ_ENABLE=1` (MoE A2A `86.7 GB/s`, Tree `25.3 GB/s`) or `NCCL_P2P_USE_CUDA_MEMCPY=1 + BUFFSIZE=16M` (AR `27.4 GB/s`); NEVER combine both (`ncclInternalError`). |

## 11. RD13 certified TMA, barrier, `USETMAXREG` & special-register laws

| area | verified B300 (`sm_103a`) & SM120 (`sm_120a`) silicon law | engineering rule |
|---|---|---|
| **TMA `G2S` port, queue & `GATHER4`** | B300 `G2S = 125.9 B/cy/SM` (`4:1` `G2S:S2G`, `1 row/cy × min(box_w, 128 B)`); `TMA2D = 128` slots, `GATHER4 = 120–122` slots (`SYNCS = 0` slots on both chips; SM120 `14+1` skid, `G4>=256 B` & `3D+` drop 1). B300 `G4_L64` saves `-22.4% pJ/B` @ `32 B` & is `#1` @ `64 B` (`3,179 GB/s`); `L2_256B` collapses `-24.1%`. | Use `GATHER4_L2_64B` for `32–64 B` & `NONE` for `128 B` on B300 (`LDGSTS` @ `32 B` on SM120, where `L2::64B` adds `+5.77% pJ/B`). Prefer `boxDim[0] >= 128 B` on B300 (`23.90 TB/s` `100%` OOB; `4D im2col` hits `1.000 cy/px` `< 64 B`). |
| **TMA P0 traps & B300 `W128`** | `boxDim[1]!=1 → 715`; `UTMASTG` `r<0/x<0 → 715` (`r>=NROWS → 0`); `<128 B` SMEM `→ 716`; `0x080` absolute-SMEM swizzle phase-shift = `100%` silent corruption; `expect_tx >= 2^20 → 719`. `W128` is live on B300 (`18,941 GB/s` L2) and traps `715` on SM120 (`SCATTER4` & `UTMAPF.G4` live on both). | Align swizzled SMEM to full period (`256 B` `32B/ATOM_64B`, `512 B` `64B/ATOM_32B/FLIP_8B`, `1024 B` `128B`); keep `expect_tx < 2^20`; size B300 `W128` to `(128+4·wHalo)·max(C, swz_span)`. |
| **`USETMAXREG` spin leak & `504` cap** | Ungated `USETMAXREG.TRY_ALLOC` spins every `~31–35c` (`~12–14c` fail resolve, no `45c/64c` backoff), leaking **`+21.1–29.6 W`** B300 / **`+32.5–44.1 W`** SM120 (`+13.8/+32.5 W` under active FFMA). B300 `inc_net = 22 + ceil(Δ/32)` (`dec=53c`); SM120 `37 + ceil(Δ/32)` (`dec=60c`). `3-WG CTAPOOL = 504` cap. | Gate every consumer `setmaxnreg.inc` behind producer `setmaxnreg.dec` via a non-`0` `bar.arrive/sync` (BAR `1..15`), and enforce `3-WG` reg sums `<= 504` (`3×168`). |
| **`BAR 0`, `BAR.RED.POPC`, `CS2R.64` & `S2R`** | Mixed partial-count + full-CTA `BAR 0` traps `715`; `BAR.RED.POPC` is a discrete 4-warp SMSP staircase (`ceil(W/4)`, `4.86–5.33× pJ_dyn` SM120 / `-108 W` B300 vs SW); `BAR.SYNC` beats `mbarrier` `3.6–5.8× pJ_tot`. `CS2R.64` is symmetric `lo=6/hi=6` (`2.0/SM` B300); `CS2UR` is SM120-only (`S>=6` into `UMOV`/`MOV R,UR`). | Reserve `BAR 0` for `__syncthreads()`; size WGs in multiples of 4 warps; enforce `S>=6` on BOTH `CS2R.64` halves (`Rd`/`Rd+1`); never emit `CS2UR` on B300; remember `S2R` per-lane (`32c` B300 / `27c` SM120) caps at `0.500/SM` on MIO/LSU (serialized with `LDS`), and `S2UR` adds `+9..10c`. |
| **Real B300 `tcgen05` & `LTC64B` payoffs** | `relinquish_alloc_permit` unlocks `1→4/2 CTAs/SM` (`+32–48%`, `617 TF` BF16 / `1,029–1,057 TF` FP8); `bit-17` (`0x20000`) + `2× STSM.x2` / `8 B 2× STS.64` wins `+48–81%` (`-15..-38% pJ/B`); `LDG.E.LTC64B` wins `+45–50%` open-row (`-27..-29% pJ/B`) & `-137..-143 W` random on `8 GiB` Cold-HBM3e. | Emit `UVIRTCOUNT.DEALLOC.SMPOOL` whenever `ncols <= 256`; split concurrent epilogues across `0x20000` with `2× STSM.x2` (8 consumer warps) or `st.volatile` `8 B 2× STS.64`; use `ld.global.cg.L2::64B` on B300 `<= 64 B` PagedKV/MoE gathers. |

## 12. RD14 certified scheduler-mark, TMU/integer, Copy Engine, cuBLAS & Gen-2 FP4 MMA laws

| area | verified B300 (`sm_103a`) & SM120 (`sm_120a`) silicon law | engineering rule |
|---|---|---|
| **`bits[124:122]` & deferred barriers (`KK`)** | `BAR.SYNC.DEFER_BLOCKING` requires cumulative `d >= 6` across spacers (`S=5` / `S=1+sp=4` slips `99.5–99.9%`; `[S00,Y=0]` hard drain); `BAR.* [EX=0b101]` clobbers 1-bit `pending_bar` (`444/444`, `N-1` `BAR.ARV`; `SYNCS.ARRIVE [EX]` safe); dual-`EX` `FENCE.VIEW.ASYNC.S + UBLKCP` needs `MEMBAR.ALL.CTA`. | Enforce `d >= 6` (keep `>= S08` before `MEMBAR.SC.CTA`), forbid `BAR.* [EXEMPT]`, keep `MEMBAR.ALL.CTA` between dual-`EX` async-proxy ops, and pass PTX `suspendTimeHint` (`NANOSLEEP.SYNCS`) to `mbarrier.try_wait.parity`. |
| **TMU, `FIRST_N 53`, `SUST`, carry & `IMAD` (`LL`)** | Unified `LDG+TLD/TLD4/SULD` `SBx` freezes the next load even onto an empty `SBy` at `54` (`FIRST_N 53->54`); B300 TMU forces `128 B` L2 fill (`-42.1%` vs `L2::64B`); `SUST` beats all 5 `STG` modes (`+19.5–34.5%` L2); `SUST -> TLD 2D` is `CCTL.IVALL`-immune; `IADD3 -> IMAD.X` needs `S05`; `IMAD.HI` odd `Rc` traps `715`; `IMAD.WIDE` `Rd_hi -> Ra/Rb` corrupts at `S01..S03`. | Cap `SBx <= 53` before subsequent loads; cure `SUST -> TLD` via `SULD` or kernel boundary; enforce `IADD3 -> IMAD.X >= S05`, even `Rc` on `IMAD.HI`, and `IMAD.WIDE Rd+1 -> Ra/Rb >= S04`; offload uniform `POPC`/`FLO`/`BREV` to `UPOPC`/`UFLO`/`UBREV` (`3.85×`, `23–56×` lower `pJ_dyn`). |
| **`cuMemcpyBatchAsync`, `LAZY` & cuBLAS (`NN`)** | Idle H2D `<= 24,576 B` hits a `2.37–3.04×` B300 / `1.74–2.30×` SM120 inline `COMPUTE` cliff (`cap=64..128` wins `+12.4–13.1%` on `117,216 B`); `LAZY` deadlocks `cuStreamWaitValue*` even on `cudaStreamNonBlocking`; B300 cuBLAS `< 13.8.2.12` drops `ALGO_ID=66` K-tails (`TF32` `1,784` shapes in `13.6.0.2`, `SM_COUNT_TARGET=16` injects `272`; SM120 immune). | Mandate `CU_MEMCPY_FLAG_PREFER_OVERLAP_WITH_COMPUTE` (`0x1`) on `<= 24 KiB` H2D batches (or per-call timing `cudaEventRecord`, never `DisableTiming`), `cap=64..128` on large lists, `EAGER`/`cudaFuncGetAttributes` for `WaitValue*`, and `cuBLAS >= 13.8.2.12` (`130802`) on B300. |
| **Gen-2 FP4 MMA & unpadded `DFMA` (`MM`)** | Live `SM120 (OMMA.SF) == B300 (UTCOMMA) != B200` (`0 / 38,426` diffs, `206/206` identical vs B200): `q = max(S, raw_exp(C)) - 35`, `K=16`, `R - S <= 12` (`48b`); `cta_group::2 == ::1` (`0 / 250.8M` incl. `mxf4_k96`). Unpadded `DFMA` = `54.0c` B300 (`55.0c` SM120) SM-shared pipe (`2.72×` `W=1`, `1.97×` `W=2`). | Rely on bitwise NVFP4/MXF4 single-tile portability between SM120 and B300 (not B200); strip `ptxas`'s `64c` static `NOP` sled on `ILP=8` `DFMA` kernels to saturate the shared FP64 pipe at `W=2`. |
