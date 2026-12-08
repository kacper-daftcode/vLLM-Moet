# tools/sm120_zplane — SM120 Zero-Plane 12+4 (BF16) and 24+8 (FP32)

Shared Blackwell `sm_120` hardware-compressed lossless BF16 GEMV/small-batch GEMM (`M = 1..8`),
dynamic BF16 KV-cache, and FP32 `24+8` helpers. Reuses
[`tools/dsv41_sm120/moe_l2/vmm_compress_sm120.py`](../dsv41_sm120/moe_l2/vmm_compress_sm120.py) for
fail-closed CUDA VMM `CU_MEM_ALLOCATION_COMP_GENERIC = 1` allocation and writes every compressed
plane through GPU SM coalesced 128-bit stores so Blackwell's L2-ROP compressor assigns Tier-0
Zero-Clear comptags.

## Mechanism

- **BF16 `12+4`:** each BF16 magnitude is bias-shifted by `(bias << 7) mod 2^15`. `lo8` (50%) and
  `mid4` (25%, sign + bits `10:8`) live in standard uncompressed GDDR7; `hi4` (25%, bits `14:11`
  XOR `mode`) lives in a VMM `COMP_GENERIC = 1` buffer. Logical size equals raw BF16 (`0 B` extra
  logical bytes), and reconstruction is 100% bit-exact for all 65,536 BF16 bit patterns.
- **Auto-bias calibrator:** searches `bias in 0..15, mode in 1..15` in `< 5 ms` (sub-millisecond on
  GPU) to maximize all-zero 128 B lines on `hi4`, automatically falling back to raw BF16 when the
  zero-line fraction drops below `VLLM_MOET_ZPLANE_MIN_ZERO_LINE_FRAC` (default `0.85`).
- **Dispatch boundary:** `M in 1..8` (`K % 512 == 0`) runs the scalar Zero-Plane `12+4` kernel with
  FP32 accumulation (`M > 8` hands off to cuBLAS); `ZPlaneM16K32Weight` (`K % 32 == 0, N % 16 == 0`)
  and `ZPlaneM8K64ExactWeight` (`K % 64 == 0, N % 8 == 0`) use `mma.sync.aligned.m16n8k16` Tensor
  Core tiles with Split-K and PDL across `M in 1..16`. `ZPlaneM8K64ExactWeight` reproduces cuBLAS
  bit-for-bit per K-slice (`step = 320` / `192` / `K`) via flat ascending FP32 reduction.
- **Dynamic BF16 KV-cache & FP32 `24+8`:** `kv_write_zplane` / `kv_read_zplane` support flat and
  128 B-aligned paged BF16 KV buffers (`page_elems % 256 == 0`); `ZPlaneFP32Tensor` splits FP32 into
  `lo16` + `mid8` (uncompressed) and byte-3 XOR `mode_b3` (`COMP_GENERIC = 1`).

## Files

| file | what |
|---|---|
| `zplane_bf16_sm120.cu` | SM120 CUDA kernels (`calibrate`, `pack`/`unpack`, `M = 1..8` scalar GEMM, Split-K `m16k32` HMMA `M = 1..16`, bit-exact cuBLAS-slice `m8k64` with PDL, flat & paged KV write/read, FP32 `24+8`, cold-L2 flush) exported as a C-ABI shared library |
| `zplane_bf16_sm120.py` | Python/PyTorch ctypes wrapper reusing `vmm_compress_sm120.py`, calibrators, `ZPlaneBF16Weight`, `ZPlaneM16K32Weight`, `ZPlaneM8K64ExactWeight`, `ZPlaneBF16KVCache`, `ZPlaneFP32Tensor`, and switch policy helpers |
| `patch_vllm_zplane_lm_head_sm120.py` | anchored, idempotent patcher for DeepSeek-V4.1 `lm_head` (`VLLM_MOET_ZPLANE_LMHEAD=1`, bit-exact BF16 alternative to MXFP8 `lm_head`) |
| `patch_vllm_zplane_bf16_sm120.py` | anchored, idempotent patcher for Ripple-65B / generic BF16 linears (`qkg_proj`, `v_proj`, `o_proj`, DFlash2) and `LogitsProcessor._apply_head` at `M <= 8` (`VLLM_MOET_ZPLANE_BF16=1`) |
| `patch_vllm_zplane_kv_sm120.py` | anchored, idempotent opt-in BF16 KV page writer/reader hook on `FlashAttentionImpl.do_kv_cache_update` (`VLLM_MOET_ZPLANE_KV=1`) |
| `test_zplane_sm120.py` | live SM120 GPU verification (65,536 BF16 bit roundtrip, 0 bit diffs vs RAW, `<= 6.1e-6` vs cuBLAS, bit-exact `m8k64` router PDL + CUDA Graph parity vs cuBLAS, Split-K `m16k32`, KV & FP32 bit-exactness, cold-L2 speedup, `--verify-only` for `compute-sanitizer`) |
| `test_zplane_cpu.py` | CPU unit tests for env switches (default off), site filtering, calibrators, fallback policy, and idempotent `--check` patching |

## Runtime switches (default OFF `0`)

| variable | default | effect |
|---|---|---|
| `VLLM_MOET_ZPLANE_LMHEAD` | `0` | enable bit-exact BF16 Zero-Plane `12+4` on DeepSeek-V4.1 `lm_head` for `M <= 8` |
| `VLLM_MOET_ZPLANE_BF16` | `0` | enable bit-exact BF16 Zero-Plane `12+4` on unquantized BF16 linears and `lm_head` for `M <= 8` |
| `VLLM_MOET_ZPLANE_KV` | `0` | enable opt-in BF16 KV page writer/reader hook (`ZPlaneBF16KVCache`) |
| `VLLM_MOET_ZPLANE_ROUTER_SITES` | empty | comma-separated `bf16_replica_gemm_sm120` sites (`router`, `compressor`) routed through `m8k64` Zero-Plane `12+4` with PDL for `M <= 16` |
| `VLLM_MOET_ZPLANE_ROUTER_EXACT` | `1` | require strict bit-for-bit cuBLAS K-slice parity (`m8k64`) when `VLLM_MOET_ZPLANE_ROUTER_SITES` is set (`0` uses non-exact 20-slice `m16k32`) |
| `VLLM_MOET_ZPLANE_BF16_SITES` | `all` | comma-separated layer prefix substrings matched when `VLLM_MOET_ZPLANE_BF16=1` |
| `VLLM_MOET_ZPLANE_MAX_M` | `8` | maximum batch rows `M` routed to Zero-Plane (`1..8`; `M > max_m` hands off to cuBLAS) |
| `VLLM_MOET_ZPLANE_MIN_ZERO_LINE_FRAC` | `0.85` | minimum 128 B all-zero line fraction on `hi4`; tensors below threshold fall back to raw BF16 |
| `VLLM_MOET_ZPLANE_KEEP_RAW` | `1` | keep raw BF16 weight resident for zero-latency `M > 8` cuBLAS handoff (`0` unpacks transiently) |
| `VLLM_MOET_ZPLANE_SO` | unset | optional path to a prebuilt `libzplane_bf16_sm120.so` |

## Measured SM120 performance (cold-L2, 512 MiB flush, median of 15 reps, 0 bit diffs vs RAW)

Measured on RTX PRO 6000 Blackwell (`sm_120`, 188 SMs, 128 MiB L2) via `test_zplane_sm120.py` and CUDA-graphed 40-layer router sweeps:

| workload | shape / size | `128B-zero` | `cuBLAS` / `RAW` -> `ZP-COMP` | speedup | peak eff. BW |
|---|---|---:|---|---:|---:|
| DS4.1 `lm_head` (`M = 1, 2, 4, 8`) | `65536x5120` (640 MiB) | `98.12%` | `380.9 -> 262.1 us` (`M=1`) | `1.453x` (`1.367x` / `1.323x` / `1.124x`) | `2560.0 GB/s` |
| DS4.1 `40x router` `m8k64` bit-exact (`M = 6, 7, 8, 12, 16`, PDL, CUDA Graph) | `40 x 384x5120` (150 MiB) | `97.32%` | `233.5` cuBLAS / `194.5` Step 11 -> `159.7 us` (`M=8`); `241.7 -> 190.4 us` (`M=16`) | `1.462x` vs cuBLAS / `1.218x` vs Step 11 (`M=8`); `1.269x` (`M=16`), 0 bit diffs vs cuBLAS | `1010.5 GB/s` |
| Ripple `qkg_proj` (`M = 1, 2, 4, 8`) | `5376x5120` (52.5 MiB) | `98.03%` | `34.8 -> 26.6 us` (`M=1`) | `1.308x` (`1.216x` / `1.214x` / `1.000x`) | `2067.7 GB/s` |
| Ripple `o_proj` (`M = 1, 2, 4, 8`) | `5120x2560` (25.0 MiB) | `98.00%` | `20.5 -> 16.4 us` (`M=1..4`) | `1.250x` (`1.250x` / `1.250x` / `1.000x`) | `1600.0 GB/s` |
| Dynamic BF16 KV-cache (W / R) | `256 MiB` | `97.5%` | `1885.7 -> 2080.5` W / `1899.6 -> 2473.1 GB/s` R | `1.10x` W / `1.302x` R | `2473.1 GB/s` |
| FP32 `24+8` AdamW `v` (READ) | `256 MiB` (`mode_b3=0x36`) | `99.99%` | `1899.6 -> 2473.1 GB/s` | `1.302x` | `2473.1 GB/s` |

## Tests

```bash
python3 -m unittest tools/sm120_zplane/test_zplane_cpu.py -v
python3 tools/sm120_zplane/test_zplane_sm120.py
compute-sanitizer --tool memcheck --error-exitcode 1 python3 tools/sm120_zplane/test_zplane_sm120.py --verify-only
```
