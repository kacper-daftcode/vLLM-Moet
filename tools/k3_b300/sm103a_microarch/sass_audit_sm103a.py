#!/usr/bin/env python3
"""Reusable B300 (`sm_103a`) SASS linter & microarchitecture auditor.

Checks any `sm_103a` (or `sm_100a`) cubin, `cubit --frozen` SASS dump, or `cuobjdump -sass` dump
against the silicon-verified B300 microarchitecture laws:

  1. `LDTM_16X256B_CLIFF`: flags `LDTM.16dp256bit*` (`2.78x` TMEM readback cliff at equal 16 KB/it:
     `218.6 B/cy/SM` vs `607.9 B/cy/SM` for `LDTM.32x32b.x32`) and split half-warp
     `LDTM.16dp32bit_t0_t15`/`t16_t31`.
  2. `STTM_16X256B_CLIFF`: flags `STTM.16dp256bit*` / `STTM.16x256b*` (`3.24x` TMEM write cliff at
     equal 16 KB/it: `247.4 B/cy/SM` vs `800.4 B/cy/SM` for `STTM.32x32b.x32`, dual-port `+1.7%`
     with MMA).
  3. `FFMA2_IMAD_HFMA2_HAZARD`: flags `d=1` same-basic-block adjacencies between packed FP32
     (`FFMA2`/`FMUL2`/`FADD2`) and `{IMAD, HFMA2, HMUL2, HADD2}` (`0%` overlap on B300 SMSP).
  4. `FFMA2_NO_REUSE_RF_WALL`: flags hot loops with `>= 4` packed FP32 (`FFMA2`/`FMUL2`/`FADD2`)
     ops reading 3 distinct vector registers (`Ra`, `Rb`, `Rc`, excluding `UR`/`RZ`/immediates)
     with `0%` effective `.reuse` coverage (`3.00 cy/FFMA2` RF read-port wall: `6.00/12.00 cy` at
     `2w/4w`, zero mod-8 bank conflict; any single `.reuse` + `yield=1` hits `2.125 cy/FFMA2`
     [`4.25/8.53 cy`, `+41.2%`; `yield=0` nullifies `.reuse`]; `FFMA2_R_R_UR_R` hits the exact
     `2.00 cy/FFMA2` floor [`4.00/8.02 cy`, `+50.5%` vs `RRR r=0`, `+6.4%` over `RRR .reuse`]).
  5. `MUFU_EX2_B2B_STALL`: flags back-to-back `MUFU.EX2` instructions with `S >= 6` unoverlapped
     SFU drain stalls (target `1x FFMA2 : 2x MUFU.EX2` interleave at `~5.3-5.5 hw cy/EX2`).
  6. `MUFU_EX2_BF16X2_TRAP`: flags `MUFU.EX2.BF16x2` / `MUFU.EX2.F16x2` (`1.00x` element rate,
     `+30%` latency `18.69` vs `14.38 cy`, `10,870x` error vs FP32, `-9.86%` FA4 E2E regression).
  7. `SCALAR_FP32_OR_SHFL_MAX`: flags multi-stage `SHFL.BFLY + FMNMX` warp-max trees missing
     `CREDUX.MAX.F32` (`4.04x` slower in 32-lane row-coop) and hot loops dominated by scalar
     `FFMA`/`FMUL`/`FADD` alongside `MUFU.EX2` without packed `FFMA2`/`FMUL2`/`FADD2`.
  8. `UTCCP_MMA_CONTENTION`: flags `UTCCP` (`tcgen05.cp` SMEM->TMEM) interleaved inside a hot loop
     containing `UTCHMMA` / `UTCQMMA` / `UTCOMMA` (`53.7-63.7 B/cy/SM`, `12.6-14.9x` slower than
     `STTM.32x32b.x32`, stalls concurrent `tcgen05.mma` by `+37.2%`; `STTM` dual-port adds `+1.7%`).
  9. `LDG128_HBM3E_BW_GAP`: advisory when a streaming hot loop relies solely on `LDG.E.128`
     (`>= 4` ops) with `0` `LDG.E.256` / `UTMALDG` (`LDG.256 .cs` reaches `7,338 GB/s` vs
     `6,215 GB/s` for `LDG.128`, `+18.1%` on B300 HBM3e).
  10. `RLVR_K96_DIVERGENCE`: flags `UTCOMMA` `K=96` / `k_size=1` (`idesc` bit 31 = 1), which
      diverges on `19.92%` (`204/1,024`, `max_ulp=16`) of varying-scale MXFP4 vectors vs `K=64`
      and SM120 `OMMA.SF` (`info` advisory by default; `error` under `--rlvr-deterministic`).
  11. `ACOLLECTOR_COMMIT_FLUSH`: flags `UTCBAR` / `UTCCOMMIT` / `TCGEN05.COMMIT` issued inside an
      active `.A_KEEP` -> `.A_REUSE` sequence (`error`, flushes the 1-slot A-Collector back to
      SMEM immediately), plus advisory when multi-MMA inner loops (`>= 4` MMAs) omit `.A_KEEP` /
      `.A_REUSE`.
  12. `TWO_CTA_LDS128_CONTENTION`: flags `LDS.128` inside an inner loop containing `2CTA` MMA
      (symmetric `2.13x` SMEM read cliff on both Leader and Follower SMs).
  13. `SETMAXNREG_SPILL_MERGE_TRAP`: flags `USETMAXREG` kernels exhibiting high `LDL`/`STL` spill
      counts (`>= 16` ops), indicating `ptxas` CFG reconvergence merging `min(inc, dec)` at
      `__syncthreads()`.
  14. `LDL_STL_L1_SPILL_CLIFF`: flags heavy `LDL`/`STL` local-memory spill loops risking B300's
      `5.04x` L1->L2 spill cliff (`47.8 -> 241.1 cy/sector`) past ~56 spilled regs/thread under
      `>= 192 KB` SMEM (`3.25x` on SM120).
  15. `PDL_LDG_CONSTANT_ABOVE_ACQBULK`: flags `LDG.*.CONSTANT` issued before `ACQBULK`
      (`griddepcontrol.wait`) in PDL kernels (`const __restrict__` / `__ldg` / `ld.global.nc` on
      dynamic predecessor buffers causes silent stale-data corruption up to `max_err=0.986`).
  16. `BAR_DEFER_BLOCKING_TIMER_SLIP_PAST`: flags `BAR.SYNC.DEFER_BLOCKING` followed by
      `CS2R`/`CS2UR` without an intervening `mio_pipe`/`cbu_pipe` op (`-50 us` timer slip-past).
  17. `B300_STS128_THROTTLE`: flags back-to-back `STS.128` / `STSM.*.4` SMEM stores hitting
      B300's hardwired `7/8` (`112.0 B/cy/SM`) throttle (`2x STS.64`/`STSM.x2` yields `+13.9-15.7%`).
  18. `LDG_LTC256B_OVERFETCH`: flags `LDG.*.LTC256B` (`-33..-37%` sparse BW collapse, `2.64x`
      HBM3e `mJ/GB`, `0%` seq gain; use `L2::64B` on sparse `<=64 B` gathers for `-113..-154 W`).
  19. `LDG_BARE_NA128_L2_EF_TRAP`: flags bare `LDG.E.{NA,CS}.{64,128}` without `.ENL2` or an explicit
      `createpolicy` `desc[UR]` (`0x16f`/`0x14f`), which silently demotes L2 to `1/16`-way `.EF` and
      spills to HBM3e (`.NA`: `3.44x` dyn pJ/B, `63.7%` MemUtil, rescued `-68.1%` energy / `2.72x` BW /
      `0.0%` MemUtil via `desc[0x16f00000]`; `.CS`: `2.28x`, `41.1%` MemUtil; RD8 Note `#028`).
  20. `B300_L1_ICACHE_32KB_CLIFF`: flags kernels whose `.text` exceeds B300's halved `32 KB/TPC`
      L1 I$ (`2.46x` W=1 miss penalty at `48 KB`; `+7-46%` warp-spec, `+14-64%` branchy `W<=16`).
  21. `MUFU_EX2_RCP_SILU_GELU_ANTIPATTERN`: flags 2-MUFU `MUFU.EX2 + MUFU.RCP` elementwise
      sigmoid/SiLU/GELU chains where single-op `MUFU.TANH` (`tanh.approx.f32`) wins `1.33-1.73x`.
  22. `RFC_ZERO_WRITE_SNOOP_HAZARD`: P0 (#024) 6-entry `(3 ports x 2 banks)` RFC abstract
      interpreter detecting silent stale-register reads at `S >= 6` (`hi[45]=1`) when a
      `.reuse`-cached GPR is overwritten on ANY pipe (including self-overwrite `Rd, Rd.reuse`)
      without intervening read-eviction on `(port, R%2)` or `hi[45]=0` (`Y`) flush.
  23. `STS_TO_ASYNC_MISSING_FENCE_VIEW`: P0 (#025) flags generic SMEM stores (`STS`/`STSM`)
      followed by async-proxy SMEM consumers (`UTMASTG`/`UTMAREDG`/`UTCHMMA`/`UTCQMMA`/`UTCOMMA`)
      without `FENCE.VIEW.ASYNC.S` (`MEMBAR.{ALL,SC}.CTA` and `BAR` do NOT drain MIO->async:
      `3.8-26.1%` live corruption on `UTMASTG`, `7.3-8.6%` on `UTCHMMA`).
  24. `STTM_HOISTED_SYNCS_ARRIVE`: P0 (#025) flags `ptxas 13.3` scheduling `SYNCS.ARRIVE` /
      `BAR.ARV` above trailing `STTM` stores when `tcgen05.fence::before_thread_sync` (`NOP`) is
      omitted under `mbarrier.arrive.relaxed`.
  25. `FENCE_PROXY_ALIAS_SYS_LANDMINE`: P1 (#025) flags `MEMBAR.SC.SYS` + `CCTL.IVALL` without
      `ERRBAR` (`fence.proxy.alias` landmine: `1,643c` B300 / `800c` SM120 + `3.75-3.81x` 64 KB
      L1D wipe).
  26. `UNNECESSARY_CCTL_IVALL_REDUCTION`: P1 (#025) flags `CCTL.IVALL` inside natural loops
      (e.g., `ld.acquire.gpu` spin-poll loops wiping L1D) and `ATOMG` with dead destination `RZ`
      where fire-and-forget `REDG` + `ld.relaxed.gpu + LDG.E.CG` wins up to `3.57x`.
  27. `IMAD_WIDE_SAME_PARITY_SRC`: P1 (#024) flags `IMAD.WIDE` with uncached same-parity
      `src0, src1` (`EE`/`OO`, `+25%`: `5c` vs `4c`) or `src0/1 in {src2, src2+1}` non-dedup RF
      bank collisions.
  28. `URF_128B_QUAD_CONFLICT`: P1 (#024) flags multi-quad uniform ALU reads (`|{UR_i >> 2}| >= 2`)
      against Blackwell's single 128-bit-aligned quad URF read port `UR[4k:4k+3]` (`cyc = max(II_ALU,
      |{UR_i >> 2}|)`).
  29. `MOV_PIPE_FLIP_B300`: P0/P1 (#024) flags `MOV -> FFMA/FADD/FMUL/FFMA2` RAW gaps `< 5c` on
      B300 (`sm_103a` executes `MOV` on the INT32 pipe: `MOV -> FFMA = 5c`, `MOV -> IADD3 = 4c`,
      mirror of SM120 `4c / 5c`).
  30. `RD9_B300_Y1_STALL_GE12`: P0 universal B300 `[Y=1, S12..S15]` silent stall-collapse ban
      (`S12/S13` execute as `<= 1c`, `S14/S15` collapse to `2..7c` at `W=32`, `444/444` silent
      corruption; require strict `Y=0` whenever `stall >= 12`).
  31. `RD9_B300_TCGEN05_UR_UP_LATENCY`: P0 5-tier stratified `tcgen05` `UR/UP` latency floor across
      `UTCQMMA`/`UTCHMMA`/`UTCOMMA`/`UTCMMA`/`UTCIMMA`/`UTCBAR` (checking BOTH operands AND `@UPx`
      predicate guard, expanding `gdesc[UR_k]` to `{UR_k, UR_{k+1}}`): `UMOV->tmem = 1c`,
      `UMOV->gdesc = 2c` (`[Y=1, S01]` fails `444/444`), `UIADD3/ULOP3/ULEA/UIMAD/USHF/USEL/UPRMT
      -> gdesc/tmem = 8c`, `UISETP/UFSETP/UPLOP3 -> acc UPx = 9c`, `UISETP/UFSETP/UPLOP3 -> @UPx
      guard = 10c`, strict `Y=0` at `>= 12c`.
  32. `PDL_REDUNDANT_FENCE_BEFORE_PREEXIT`: P1 warning flagging redundant `__threadfence()`
      (`MEMBAR.{SC,ALL}.GPU` / `CCTL.IVALL`) within `<= 8` insns before `PREEXIT` with no
      intervening global store/atomic (`+397 ns/k` SM120 / `+502 ns/k` B300; PTX `ACQBULK` already
      guarantees primary CTA completion + global visibility).
  33. `NONFTZ_EX2_WRAPPER_TRAP`: P1 warning flagging the 4-insn non-FTZ `ex2.approx.f32` wrapper
      (`FSETP.GEU.* -126` -> `@!P FMUL 0.5` -> `MUFU.EX2` -> `@!P FMUL`; raw `MUFU.EX2` early-out
      is `biased_exp >= 0x86` / `|x| >= 128.0f`, opening the `(-256.0, -126.0)` trap and costing
      `-4.72%..-5.33%` TF / `+4.96%..+5.80%` J on B300).
  34. `BAR_DEFER_BLOCKING_STALL_LT8`: P0 (RD11) requires `BAR.SYNC.DEFER_BLOCKING` to carry
      `>= S08` before `MEMBAR.SC.CTA` on B300 (`[Y:S01] + MEMBAR.SC.CTA` still bypasses `8,101c`!).
  35. `CCTL_RML2_DIRTY_DISCARD`: P0 (RD10) flags `CCTL.E.RML2` (`discard.global.L2`, `100.0%`
      silent data loss across all 11 dirty modes on B300 & SM120 including `st.wt`/`membar.sys`).
  36. `UMEMSETS_NON_URZ_TRAP715` & `UMEMSETS_MISSING_FENCE_VIEW`: P0 (RD10) enforces `URZ`-only
      fill operand (non-`URZ` traps `715` even when `UR=0`) and mandatory `FENCE.VIEW.ASYNC.S`
      before SMEM/async consumers (`100/100` torn reads across full `1,024c` sweep on B300).
  37. `UTCCP_LDTM_RAW`: P0 (RD10) flags `UTCCP` -> `LDTM` without intervening `UTCBAR`/`UTCCOMMIT`
      (`200/200` silent RAW corruption when only `BAR.SYNC` separates `UTCCP` and `LDTM`).
  38. `TWO_CTA_SB_WAR` & `TWO_CTA_MULTIWARP_ALLOC`: P0 (RD10) flags `cta_group::2` MMA followed
      by SMEM writes without multicast `UTCBAR` (`200/200` silent Follower `sB` zeroing bare-metal,
      `0/200` under `memcheck`) and un-predicated `UTCATOMSWS.2CTA` (`Trap 719`).
  39. `B300_BRA_STALL_LT4`: P0 (RD11) flags `BRA`/`BRA.U` carrying `stall < 4` (`S01..S03` triggers
      B300 wrong-path speculative fetch `+3.00c` diagonal `0x40/0x50/0x60` cliff & `+141.3%` `pJ_dyn`).
  40. `SB_CAPACITY_OVERFLOW_54`: P0 (RD11/RD14 `LL-4`) enforces Blackwell's exact `54`-op
      unified `SB0..SB5` pending scoreboard cap across `LDG` + `TLD`/`TLD4`/`TEX`/`SULD`
      (`54 -> 55` FIFO cliff; stripe `W4/W5` for `4.09x` B300 / `3.68x` SM120 rescue).
  41. `ATOMS_CAST_SPIN_SMEM` & `ATOMS_POPC_INC_CLIFF`: P1 (RD12) flags `ATOMS.CAST.SPIN[.64]`
      F32/U64 software CAS spin-loops and `ATOMS.ADD`/`ATOMS.INC` `32x` `POPC` trigger cliffs
      (while allowing `ATOMS.POPC.INC.32 RZ` and `red.shared.inc [a], 0xffffffff`).
  42. `B300_TMA_SMEM_BIT17_CONFLICT`: P1 (RD12) flags same-direction concurrent TMA + warp SMEM
      staging sharing physical `bit 17 / 128 KiB` (`0x20000`) on B300 (SM120 `64 KiB` cure fails flat).
  43. `MUFU_PACKED_NON_EX2_TRAP715`: P0 (RD11) flags all 14 non-`EX2` packed `MUFU.{F16x2,BF16x2}`
      opcodes that trap `CUDA 715` on live B300 silicon.
  44. `CS2R64_STALL_LT6`: P0 (RD13) enforces symmetric `lo=6 / hi=6` stall floor after 64-bit `CS2R`
      (no `.32`) to any reader of `Rd` OR `Rd+1` (`S=1..5` reads STALE on BOTH halves on B300 & SM120!).
  45. `B300_CS2UR_ABSENT_TRAP`: P0 (RD13) rejects `CS2UR` (`0x8cb`), which is SM120-only and absent
      from the B300 `sm_103a` ISA (`Trap 715`).
  46. `BAR0_PARTIAL_COUNT_TRAP715`: P0 (RD13) flags mixed partial-count `BAR.{SYNC,RED} 0, <count>`
      and full-CTA `BAR.{SYNC,RED} 0` (`__syncthreads()`) in the same kernel (`CUDA 715` on B300 & SM120;
      reserve `BAR 0` strictly for full-CTA sync and use `BAR 1..15` for subgroups).
  47. `USETMAXREG_UNGATED_SPIN` & `THREE_WG_CTAPOOL_504_CAP`: P0 (RD13) flags ungated
      `USETMAXREG.TRY_ALLOC` spin-wait loops (`+21.1-29.6 W` B300 / `+32.5-44.1 W` SM120; cure with
      non-`0` `bar.arrive/sync`) and 3-WG CTAPOOL sums exceeding the hard `504` (`3x168`) hardware cap.
  48. `TMA_SMEM_ALIGN_128B_TRAP716` & `TMA_SWIZZLE_0X080_PHASE_TRAP`: P0 (RD13) enforces `128 B`
      SMEM alignment (`rc=716` even under `SWZ_NONE`) and warns on `0x080`-phase offsets (`100%`
      silent corruption under non-NONE swizzles; require `256/512/1024 B` period alignment).
  49. `TMA_MBAR_EXPECT_TX_20BIT_TRAP719` & `TMA_UTMASTG_NEG_COORD_TRAP715`: P0 (RD13) rejects
      `mbarrier.expect_tx >= 2^20` (`1,048,576 B -> rc=719`) and negative `UTMASTG` coordinates
      (`r<0` or `x<0 -> rc=715`, whereas `r>=NROWS -> rc=0`).
  50. `UTMALDG_3D_W128_SPARSE_STRIDE`: P1 (RD13) guards B300-exclusive `UTMALDG.3D.W128` SMEM
      staging against `C_bytes < swz_span` sparse-stride doubling (`8,192 B` @ `C=32 B, SWZ_64B`;
      `16,384 B` @ `C=64 B, SWZ_128B`) and `0x080` alignment.
  51. `TCGEN05_MISSING_RELINQUISH_ALLOC_PERMIT`: P1 (RD13) advises emitting `UVIRTCOUNT.DEALLOC.SMPOOL`
      (`tcgen05.relinquish_alloc_permit`) on `tcgen05.alloc` kernels with `ncols <= 256` (`+32-48%` TF).
  52. `BAR_DEFER_ARM_D6`: P0 (RD14 `KK-1`) enforces cumulative issue distance `d >= 6` across
      intervening Class-0 ALU spacers after `BAR.SYNC.DEFER_BLOCKING` before any Class 1-3 op
      (`S=5` / `S=1+sp=4 [d=5]` slips `99.5-99.9%`; `d >= 6` = `0/192,400`; `[S00, Y=0]` hard drain
      exempt; preserves `>= S08` before `MEMBAR.SC.CTA`).
  53. `BAR_EXEMPT_PENDING_CLOBBER`: P0 (RD14 `KK-3`) bans any `BAR.*` carrying `bits[124:122] == 0b101`
      (`EXEMPT`), which clobbers the 1-bit `pending_bar` latch (`444/444` stale; `BAR.ARV [EX]`
      clobbers exact `N-1` warps; `SYNCS.ARRIVE [EX]` is 100% hardware-disjoint & safe).
  54. `ASYNC_PROXY_DUAL_EXEMPT`: P0 (RD14 `KK-4`) rejects `FENCE.VIEW.ASYNC.S [EX]` followed by
      `UBLKCP*`/`UTMA* [EX]` without an intervening `MEMBAR.ALL.CTA` (`BBBB` wall; `444/444` stale).
  55. `SB_FIRST_N_53_CROSS_BARRIER_FREEZE`: P0 (RD14 `LL-4`) flags reaching `54` pending unified
      `LDG`/`TLD`/`TLD4`/`TEX`/`SULD` loads on `SBx` followed by ANY subsequent variable-latency load
      (even onto an EMPTY barrier `SBy`!) before draining `SBx` (`FIRST_N 53->54` freeze, `+429..+495c`).
  56. `SUST_TO_TLD_STALE_L1`: P0 (RD14 `LL-8`) flags same-kernel `SUST -> TLD/TEX/TLD4` (`16/16 OLD`,
      `CCTL.IVALL`-immune because `CCTL.IVALL` wipes ONLY `LDG` L1; cure = `SULD` or kernel boundary).
  57. `P0_CARRY_IADD3_IMAD_X_S05`: P0 (RD14 `LL-9`) enforces pipe-pair-dependent `P0`-carry stall
      floor (zero interlock, `Y=0/1, W=1/4`): `IADD3/IADD3.X -> IADD3.X >= S04`, cross-pipe
      `IADD3/IADD3.X -> IMAD.X >= S05` (`32/32` fail at `S04`!).
  58. `IMAD_HI_ODD_RC_TRAP715`: P0 (RD14 `LL-11`) rejects `IMAD.HI*` with odd non-`RZ` 3rd source `Rc`
      (`Rc % 2 == 1` hard-traps `CUresult = 715`).
  59. `IMAD_WIDE_RDHI_S04`: P0 (RD14 `LL-11`) rejects `IMAD.WIDE*` `Rd_hi` (`Rd+1`) consumed by
      `Ra`/`Rb` within `< 4` stall cycles (`S01..S03` silently corrupts `26/32` lanes; 3-tier bypass:
      `Rd->Rc 4.24c [S>=1]`, `Rd_lo->Ra 7.14c [S>=1]`, `Rd_hi->Ra/Rb 9.14c [S>=4]`).
  60. `UDP_BITOPS_OFFLOAD_ADVISORY`: P1 (RD14 `LL-13`) advisory for vector SFU `POPC`/`FLO`/`BREV`
      (`18c, 0.125/cy`) -> uniform UDP `UPOPC`/`UFLO`/`UBREV` (`4.25c`, `3.85x` tput, `23-56x` lower `pJ_dyn`).
  61. `DFMA_PADDED_STATIC_NOP_ADVISORY`: P1 (RD14 `MM-4`) advisory for `ptxas`-padded `DFMA` (`64c`
      static `NOP` sled vs `54.0c` true unpadded B300 latency on SM-wide shared FP64 pipe; unpadding
      `ILP=8` `DFMA` speeds `W=1` `2.72x` and saturates at `W=2` `1.97x`).

CLI usage:
    python3 tools/k3_b300/sm103a_microarch/sass_audit_sm103a.py <file.sass|file.cubin> [--json] [--strict] [--rlvr-deterministic]
"""
from __future__ import annotations

import argparse
import collections
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from typing import Any, Sequence

SCALAR_FP32_OPS: frozenset[str] = frozenset({"FFMA", "FMUL", "FADD"})
PACKED_FP32_OPS: frozenset[str] = frozenset({"FFMA2", "FMUL2", "FADD2"})
FFMA2_HAZARD_OPS: frozenset[str] = frozenset({"IMAD", "HFMA2", "HMUL2", "HADD2"})
TCGEN05_MMA_OPS: frozenset[str] = frozenset({"UTCHMMA", "UTCQMMA", "UTCOMMA", "UTCMMA"})
TCGEN05_LAT_CONSUMERS: frozenset[str] = frozenset(
    {"UTCQMMA", "UTCHMMA", "UTCOMMA", "UTCMMA", "UTCIMMA", "UTCBAR"}
)
UDP_ALU_PRODUCERS: frozenset[str] = frozenset(
    {"UIADD3", "ULOP3", "ULEA", "UIMAD", "USHF", "USEL", "UPRMT"}
)
UPRED_PRODUCERS: frozenset[str] = frozenset({"UISETP", "UFSETP", "UPLOP3"})
GLOBAL_STORE_OR_ATOMIC_OPS: frozenset[str] = frozenset(
    {"STG", "ATOMG", "REDG", "UTMASTG", "UTMAREDG"}
)
TMA_LOAD_OPS: frozenset[str] = frozenset({"UTMALDG", "UBLKCP"})
DEFER_BLOCKING_FORCE_OPS: frozenset[str] = frozenset(
    {
        # mio_pipe (memory/fence/TMEM/TMA/TMU/barrier)
        "MEMBAR", "FENCE", "LDS", "STS", "LDG", "STG", "LD", "ST", "LDL", "STL",
        "LDSM", "STSM", "ATOM", "ATOMS", "ATOMG", "RED", "REDG", "LDGSTS",
        "UTMALDG", "UTMASTG", "UTMAREDG", "UTMAPF", "UBLKCP", "UBLKRED",
        "LDTM", "STTM", "TEX", "TLD", "TLD4", "SULD", "SUST", "CCTL", "SYNCS", "ERRBAR",
        "DEPBAR", "ACQBULK", "PREEXIT", "UTCBAR", "UTCCOMMIT", "UTCCP",
        # cbu_pipe (control/collective/sleep)
        "BSYNC", "BSSY", "BRA", "BRX", "BRXU", "CALL", "RET", "EXIT",
        "NANOSLEEP", "WARPSYNC", "ELECT", "YIELD", "VOTE", "SHFL",
        "CREDUX", "REDUX", "MATCH",
    }
)
# RD14 KK-1/KK-2 exact Class 1-3 deferred-barrier blocking ops (excludes Class 0 PPPP: CREDUX,
# UIADD3/ULOP3/USEL/ULEA/UF2FP, IADD3/MOV/FFMA/etc.; includes Class 2 BBBP UMOV/DFMA/DADD/DSETP/NOP).
DEFER_BAR_CLASS123_OPS: frozenset[str] = (DEFER_BLOCKING_FORCE_OPS - {"CREDUX"}) | frozenset(
    {
        "MUFU", "B2R", "BAR", "USETMAXREG", "UMOV", "DADD", "DFMA", "DSETP", "DMUL", "NOP",
        "UTCHMMA", "UTCQMMA", "UTCOMMA", "UTCMMA", "UTCIMMA", "UTCATOMSWS",
    }
)
SCHED_MARK_NONE: int = 0b000
SCHED_MARK_START: int = 0b001
SCHED_MARK_TILE: int = 0b010
SCHED_MARK_END: int = 0b100
SCHED_MARK_EXEMPT: int = 0b101
_SCHED_MARK_TOKENS: dict[str, int] = {
    "NONE": SCHED_MARK_NONE,
    "START": SCHED_MARK_START,
    "TILE": SCHED_MARK_TILE,
    "END": SCHED_MARK_END,
    "EXEMPT": SCHED_MARK_EXEMPT,
    "EX": SCHED_MARK_EXEMPT,
}
ASYNC_PROXY_DUAL_EXEMPT_CONSUMERS: frozenset[str] = frozenset(
    {"UBLKCP", "UBLKRED", "UTMALDG", "UTMASTG", "UTMAREDG"}
)
SB_UNIFIED_LOAD_OPS: frozenset[str] = frozenset({"LDG", "TLD", "TLD4", "TEX", "SULD"})
SFU_BITOPS: frozenset[str] = frozenset({"POPC", "FLO", "BREV"})
UDP_BITOPS: frozenset[str] = frozenset({"UPOPC", "UFLO", "UBREV"})
WARP_REDUCE_OPS: frozenset[str] = frozenset({"SHFL", "CREDUX", "REDUX", "BAR", "WARPSYNC"})
ASYNC_PROXY_SMEM_CONSUMERS: frozenset[str] = frozenset({"UTMASTG", "UTMAREDG"}) | TCGEN05_MMA_OPS
UNIFORM_MULTI_SRC_ALU_OPS: frozenset[str] = frozenset(
    {"UIADD3", "UIMAD", "ULOP3", "USHF", "USEL", "UFLO", "UPRMT", "ULEA"}
)
FP32_CONSUMER_OPS: frozenset[str] = SCALAR_FP32_OPS | PACKED_FP32_OPS
NO_GPR_DST_OPS: frozenset[str] = frozenset(
    {
        "STS", "STG", "STL", "ST", "STSM", "STTM", "SUST", "UTMASTG", "UTMAREDG", "UTMALDG",
        "UBLKCP", "UBLKRED", "UTCHMMA", "UTCQMMA", "UTCOMMA", "UTCMMA", "UTCBAR",
        "UTCCOMMIT", "UTCCP", "BRA", "BRX", "BRXU", "CALL", "RET", "EXIT", "BAR",
        "SYNCS", "MEMBAR", "FENCE", "CCTL", "NOP", "ERRBAR", "CGAERRBAR", "DEPBAR",
        "ACQBULK", "PREEXIT", "BSYNC", "BSSY", "WARPSYNC", "NANOSLEEP", "YIELD",
        "RED", "REDG", "USETMAXREG", "SETMAXNREG", "PLOP3", "HSETP2",
    }
)
B300_L1_ICACHE_BYTES: int = 32 * 1024
B300_L15_ICACHE_BYTES: int = 128 * 1024
_DESC_UR_RE = re.compile(r"\bdesc\[(UR\d+)\]", re.IGNORECASE)
_POLICY_HI_IMM_RE = re.compile(r"^0x(?:1[0246][0f]0{5}|1[0246]0)$", re.IGNORECASE)
_GDESC_UR_RE = re.compile(r"\bgdesc\[(UR\d+)\]", re.IGNORECASE)
_TMEM_UR_RE = re.compile(r"\btmem\[(UR\d+)\]", re.IGNORECASE)
_GUARD_UP_RE = re.compile(r"^@!?(UP\d+)$", re.IGNORECASE)
_UP_OPERAND_RE = re.compile(r"(?<![A-Za-z0-9_])!?(UP\d+)\b", re.IGNORECASE)
_FSETP_NEG126_RE = re.compile(r"(?<!\w)(?:-126(?:\.0+)?|0x[cC]2[fF][cC]0000)(?!\w)")
_DEPBAR_SB_RE = re.compile(r"\bSB([0-5])\s*,\s*(0x[0-9a-fA-F]+|\d+)", re.IGNORECASE)
_SMEM_IMM_OFF_RE = re.compile(r"\[\s*(?:(?:[A-Z0-9_.]+\s*\+\s*)*)(0x[0-9a-fA-F]+)\s*\]", re.IGNORECASE)

UMEMSETS_SMEM_CONSUMERS: frozenset[str] = frozenset(
    {"LDS", "LDSM", "STS", "STSM", "UTMASTG", "UTMAREDG", "UBLKCP", "UBLKRED"} | TCGEN05_MMA_OPS
)
B300_MUFU_NON_EX2_OPS: frozenset[str] = frozenset(
    {"COS", "SIN", "LG2", "RCP", "RSQ", "SQRT", "TANH"}
)
B300_SB_MAX_PENDING: int = 54
BLACKWELL_3WG_CTAPOOL_MAX_REGS: int = 504
BLACKWELL_MBAR_EXPECT_TX_LIMIT: int = 1 << 20
TMA_SMEM_OPS: frozenset[str] = frozenset({"UTMALDG", "UTMASTG", "UTMAREDG", "UBLKCP"})
_INT_IMM_RE = re.compile(r"^(-?0x[0-9a-fA-F]+|-?\d+)$")
_NEG_COORD_TOKEN_RE = re.compile(r"^-(?:0x[0-9a-fA-F]+|[1-9]\d*)$")

_VEC_REG_SRC_RE = re.compile(r"^[~|-]*(R\d+)(?:\.[A-Za-z0-9_]+)*\|?$")
_PRED_TOK_RE = re.compile(r"^!?U?(?:P\d+|PT)$", re.IGNORECASE)
_UR_REG_SRC_RE = re.compile(r"^[~|-]*(UR\d+)(?:\.[A-Za-z0-9_]+)*\|?$", re.IGNORECASE)

# Frozen cubit SASS: optional label + [B......:R-:W-:-:S05[:MARK]] + optional predicate + opcode + rest ;
_FROZEN_INSN_RE = re.compile(
    r"^\s*(?:(?P<label>[A-Za-z0-9_.$]+):)?\s*"
    r"\[(?P<bar>B[-0-5]{6}):(?P<r>R[-0-5]):(?P<w>W[-0-5]):(?P<y>[Y-]):S(?P<s>\d{2})"
    r"(?::(?P<mark>NONE|START|TILE|END|EXEMPT|EX|0x[0-7]|[0-7]))?\]\s*"
    r"(?:(?P<pred>@!?U?P\d+)\s+)?"
    r"(?P<op>[A-Z][A-Za-z0-9_.]*)\s*(?P<rest>.*?)\s*;\s*$"
)
_TRAILING_SCHED_MARK_RE = re.compile(
    r"\s*\[(NONE|START|TILE|END|EXEMPT|EX)\]\s*$", re.IGNORECASE
)
_FROZEN_RAW_RE = re.compile(
    r"^\s*(?:(?P<label>[A-Za-z0-9_.$]+):)?\s*__raw__0x(?P<hex>[0-9a-fA-F]+)\s*;\s*$"
)
# Unfrozen cubit SASS fallback
_UNFROZEN_INSN_RE = re.compile(
    r"^\s*(?:(?P<label>[A-Za-z0-9_.$]+):)?\s*"
    r"(?:(?P<pred>@!?U?P\d+)\s+)?"
    r"(?P<op>[A-Z][A-Za-z0-9_.]*)(?:\s+(?P<rest>.*?))?\s*;\s*$"
)
# cuobjdump -sass lines:
#   Function : <symbol>
#   /*0120*/  [@P0]  FFMA2 R4, ... ;  /* 0x... */
#                                      /* 0x<hi_ctrl_word> */
_CUOBJ_FUNC_RE = re.compile(r"^\s*Function\s*:\s*(\S+)\s*$", re.MULTILINE)
_CUOBJ_INSN_RE = re.compile(
    r"^\s*/\*(?P<pc>[0-9a-fA-F]+)\*/\s+"
    r"(?:(?P<pred>@!?U?P\d+)\s+)?"
    r"(?P<op>[A-Z][A-Za-z0-9_.]*)(?:\s+(?P<rest>.*?))?\s*;\s*"
    r"(?:/\*\s*0x(?P<lo>[0-9a-fA-F]+)\s*\*/)?\s*$",
    re.MULTILINE,
)
_CUOBJ_HI_RE = re.compile(r"^\s*/\*\s*0x(?P<hi>[0-9a-fA-F]{16})\s*\*/\s*$")
_CUOBJ_LABEL_RE = re.compile(r"^\s*(\.[A-Za-z0-9_.$]+):\s*$")


@dataclass(frozen=True)
class AuditFinding:
    """Single microarchitecture lint finding for a B300 (`sm_103a`) kernel."""

    law_id: str
    severity: str  # "error" | "warn" | "info"
    entry: str
    insn_index: int
    location: str
    opcode: str
    message: str


@dataclass(frozen=True)
class KernelAuditResult:
    """Quantitative B300 (`sm_103a`) microarchitecture audit summary for one kernel entry."""

    entry: str
    source_format: str
    n_insns: int
    n_loop_insns: int
    loop_hw_cycles: int
    scalar_fp32_loop: int
    packed_fp32_loop: int
    mufu_ex2_f32: int
    mufu_ex2_bf16_f16: int
    mufu_ex2_b2b_s6: int
    mufu_ex2_hw_cyc_per_op: float
    ldtm_32x32b: int
    ldtm_16x256b: int
    ldtm_16x32b_split: int
    sttm_16x256b: int
    ldtm_max_stat: int
    shfl_bfly_fmnmx: int
    credux_max_f32: int
    ffma2_imad_hfma2_d1_arith: int
    ffma2_imad_hfma2_d1_imad_mov: int
    ffma2_imad_hfma2_d1_total: int
    findings: tuple[AuditFinding, ...]
    sttm_32x32b: int = 0
    ffma2_3vec_no_reuse_loop: int = 0
    ffma2_3vec_with_reuse_loop: int = 0
    utccp_in_mma_loop: int = 0
    tcgen05_mma_loop: int = 0
    ldg_128_loop: int = 0
    ldg_256_loop: int = 0
    utmaldg_loop: int = 0
    utcomma_k96: int = 0
    acollector_keep: int = 0
    acollector_reuse: int = 0
    acollector_commit_flush: int = 0
    two_cta_mma_loop: int = 0
    lds128_in_2cta_loop: int = 0
    usetmaxnreg_ops: int = 0
    ldl_total: int = 0
    stl_total: int = 0
    ldl_stl_loop: int = 0
    text_bytes: int = 0
    pdl_ldg_const_before_acqbulk: int = 0
    bar_defer_timer_slip_past: int = 0
    b2b_sts128_pairs: int = 0
    ldg_ltc256b_ops: int = 0
    ldg_bare_na128_ops: int = 0
    mufu_ex2_rcp_pairs: int = 0
    rfc_zero_write_snoop_hazards: int = 0
    sts_to_async_missing_fence_view: int = 0
    sttm_hoisted_syncs_arrive: int = 0
    fence_proxy_alias_ops: int = 0
    cctl_ivall_in_loop: int = 0
    atomg_dead_dst_ops: int = 0
    imad_wide_same_parity_ops: int = 0
    urf_128b_quad_conflicts: int = 0
    mov_pipe_flip_hazards: int = 0
    ldg_bare_cs128_ops: int = 0
    y1_stall_ge12_hazards: int = 0
    tcgen05_ur_up_latency_hazards: int = 0
    pdl_redundant_fence_preexit: int = 0
    nonftz_ex2_wrappers: int = 0
    bar_defer_stall_lt8: int = 0
    cctl_rml2_ops: int = 0
    umemsets_non_urz_ops: int = 0
    umemsets_missing_fence_view: int = 0
    utccp_ldtm_raw_hazards: int = 0
    two_cta_sb_war_hazards: int = 0
    two_cta_multiwarp_allocs: int = 0
    b300_bra_stall_lt4: int = 0
    sb_overflow_54_hazards: int = 0
    atoms_cast_spin_ops: int = 0
    atoms_popc_cliff_ops: int = 0
    tma_smem_bit17_conflicts: int = 0
    mufu_packed_non_ex2_traps: int = 0
    cs2r64_stall_lt6_hazards: int = 0
    cs2ur_b300_traps: int = 0
    bar0_partial_count_traps: int = 0
    usetmaxnreg_ungated_spins: int = 0
    three_wg_ctapool_504_violations: int = 0
    tma_smem_align_128b_traps: int = 0
    tma_swizzle_0x080_warnings: int = 0
    mbar_expect_tx_20bit_traps: int = 0
    tma_neg_coord_store_traps: int = 0
    utmaldg_w128_sparse_stride_warns: int = 0
    tcgen05_missing_relinquish_warns: int = 0
    bar_defer_arm_d6_hazards: int = 0
    bar_exempt_clobber_hazards: int = 0
    async_proxy_dual_exempt_hazards: int = 0
    sb_first_n_53_freezes: int = 0
    sust_to_tld_stale_l1_hazards: int = 0
    p0_carry_stall_hazards: int = 0
    imad_hi_odd_rc_traps: int = 0
    imad_wide_rdhi_s04_hazards: int = 0
    sfu_bitops_ops: int = 0
    udp_bitops_ops: int = 0
    dfma_ops: int = 0
    dfma_padded_ops: int = 0

    @property
    def error_count(self) -> int:
        return sum(1 for f in self.findings if f.severity == "error")

    @property
    def warning_count(self) -> int:
        return sum(1 for f in self.findings if f.severity == "warn")

    @property
    def info_count(self) -> int:
        return sum(1 for f in self.findings if f.severity == "info")


@dataclass(frozen=True)
class SassAuditReport:
    """Top-level report covering all kernel entries in one SASS text or cubin."""

    source: str
    kernels: tuple[KernelAuditResult, ...]

    @property
    def total_findings(self) -> int:
        return sum(len(k.findings) for k in self.kernels)

    @property
    def total_errors(self) -> int:
        return sum(k.error_count for k in self.kernels)

    @property
    def total_warnings(self) -> int:
        return sum(k.warning_count for k in self.kernels)

    @property
    def total_infos(self) -> int:
        return sum(k.info_count for k in self.kernels)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "total_findings": self.total_findings,
            "total_errors": self.total_errors,
            "total_warnings": self.total_warnings,
            "kernels": [
                {
                    **{k: v for k, v in asdict(kr).items() if k != "findings"},
                    "findings": [asdict(f) for f in kr.findings],
                }
                for kr in self.kernels
            ],
        }


def decode_blackwell_ctrl_word(hi_word: int) -> tuple[int, bool, int]:
    """Decode `(stall, yield_flag, sched_mark)` from a 64-bit upper Blackwell SASS instruction word.

    On `sm_100a`/`sm_103a`/`sm_120a` 128-bit encodings (RD14 Rule #27 / `bits[124:122]`):
      - `stall = (hi_word >> 41) & 0xF`
      - `yield_flag = (((hi_word >> 45) & 1) == 0)` (`bit 109` is active-low `!yield`:
        `0` = yielding `Y=0`, `1` = no-yield `Y=1`)
      - `sched_mark = (hi_word >> 58) & 0x7` (raw 3-bit `bits[124:122]` field):
        * When `bit 109 == 0` (`yield_flag=True`, `Y=0`): hardware scheduler mark —
          `0b000=NONE`, `0b001=START`, `0b010=TILE`, `0b100=END`, `0b101=EXEMPT`,
          `0b011/0b110/0b111=no-op`.
        * When `bit 109 == 1` (`yield_flag=False`, `Y=1`): operand `.reuse` bitmask
          `[src2, src1, src0]` (note: on Class-1 `BBPP` ops such as `BAR.*` and
          `FENCE.VIEW.ASYNC.S`, `0b101` (`EXEMPT`) still releases under `Y=1`, whereas
          Class-2 `BBBP` ops such as `UMOV`/`NOP`/`DFMA` require `Y=0`).
    """
    stall = (hi_word >> 41) & 0xF
    y_flag = ((hi_word >> 45) & 1) == 0
    sched_mark = (hi_word >> 58) & 0x7
    return int(stall), bool(y_flag), int(sched_mark)


def _parse_sched_mark_token(tok: str | None) -> int:
    if not tok:
        return SCHED_MARK_NONE
    u = tok.strip().upper()
    if u in _SCHED_MARK_TOKENS:
        return _SCHED_MARK_TOKENS[u]
    return int(u, 0) & 0x7


def _extract_trailing_sched_mark(rest: str, bracket_mark: int) -> tuple[str, int]:
    m = _TRAILING_SCHED_MARK_RE.search(rest)
    if not m:
        return rest, bracket_mark
    cleaned = rest[: m.start()].strip()
    mark = _parse_sched_mark_token(m.group(1))
    return cleaned, (bracket_mark if bracket_mark != SCHED_MARK_NONE else mark)


def classify_ldtm_sttm(op: str) -> tuple[str, str, str, bool]:
    """Classify an `LDTM` / `STTM` mnemonic into `(signature, shape, vec, has_stat)`."""
    parts = op.split(".")
    kind = parts[0]
    mods = parts[1:]
    shape = "32x32b"
    for m in mods:
        if m == "16dp256bit" or m == "16x256b" or m.startswith(("16dp256bit", "16x256b")):
            shape = "16x256b"
        elif m == "16dp128bit":
            shape = "16x128b"
        elif m == "16dp64bit":
            shape = "16x64b"
        elif m.startswith("16dp32bit") or m.startswith("16x32b"):
            shape = m.replace("16dp32bit", "16x32b")
    vec = "x1"
    for m in mods:
        if re.fullmatch(r"x\d+", m):
            vec = m
    stat = [m for m in mods if m in ("STAT", "MAX", "MIN", "PACK16BIT", "EXPAND16BIT", "F32")]
    stat_str = "." + ".".join(stat) if stat else ""
    return f"{kind}.{shape}.{vec}{stat_str}", shape, vec, ("STAT" in mods)


def _parse_cuobjdump_entries(text: str) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None
    pending_label: str | None = None

    for lineno, raw_line in enumerate(text.splitlines(), 1):
        fm = _CUOBJ_FUNC_RE.match(raw_line)
        if fm:
            if cur is not None:
                entries.append(cur)
            cur = {
                "entry": fm.group(1).strip(),
                "source_format": "cuobjdump",
                "insns": [],
                "labels": {},
                "pc_to_idx": {},
            }
            pending_label = None
            continue
        if cur is None:
            continue

        lm = _CUOBJ_LABEL_RE.match(raw_line)
        if lm:
            pending_label = lm.group(1)
            continue

        im = _CUOBJ_INSN_RE.match(raw_line)
        if im:
            idx = len(cur["insns"])
            pc = int(im.group("pc"), 16)
            cur["pc_to_idx"][pc] = idx
            if pending_label is not None:
                cur["labels"][pending_label] = idx
            cur["insns"].append(
                {
                    "idx": idx,
                    "lineno": lineno,
                    "pc": pc,
                    "label": pending_label,
                    "stall": 1,
                    "y": False,
                    "cubit_y": False,
                    "sched_mark": SCHED_MARK_NONE,
                    "hw_stall": 1,
                    "has_ctrl": False,
                    "waits": frozenset(),
                    "rbar": None,
                    "wbar": None,
                    "pred": im.group("pred") or "",
                    "op": im.group("op"),
                    "rest": (im.group("rest") or "").strip(),
                    "raw": False,
                }
            )
            pending_label = None
            continue

        hm = _CUOBJ_HI_RE.match(raw_line)
        if hm and cur["insns"]:
            last = cur["insns"][-1]
            if not last["has_ctrl"]:
                hi_word = int(hm.group("hi"), 16)
                s, y, sched_mark = decode_blackwell_ctrl_word(hi_word)
                last["stall"] = s
                last["y"] = y
                # Hardware hi[45]==1 corresponds to cubit's `Y` flag (yield_flag=True; illegal at S12..S15).
                last["cubit_y"] = ((hi_word >> 45) & 1) == 1
                last["sched_mark"] = sched_mark
                last["hw_stall"] = max(2, s) if y else s
                wbar_raw = (hi_word >> 46) & 0x7
                rbar_raw = (hi_word >> 49) & 0x7
                wait_mask = (hi_word >> 52) & 0x3F
                last["wbar"] = wbar_raw if wbar_raw < 6 else None
                last["rbar"] = rbar_raw if rbar_raw < 6 else None
                last["waits"] = frozenset(b for b in range(6) if (wait_mask >> b) & 1)
                last["has_ctrl"] = True

    if cur is not None:
        entries.append(cur)
    return entries


def _parse_cubit_entries(text: str) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None
    pending_label: str | None = None

    for lineno, raw_line in enumerate(text.splitlines(), 1):
        sline = raw_line.strip()
        if not sline or sline.startswith("//"):
            continue
        if sline.startswith(".entry "):
            if cur is not None:
                entries.append(cur)
            cur = {
                "entry": sline[len(".entry ") :].strip(),
                "source_format": "cubit_frozen",
                "insns": [],
                "labels": {},
                "pc_to_idx": {},
            }
            pending_label = None
            continue
        if sline.startswith(".endentry"):
            if cur is not None:
                entries.append(cur)
                cur = None
            pending_label = None
            continue
        if cur is None:
            # Allow bare frozen snippets without `.entry`
            if _FROZEN_INSN_RE.match(raw_line) or _FROZEN_RAW_RE.match(raw_line):
                cur = {
                    "entry": "<anonymous>",
                    "source_format": "cubit_frozen",
                    "insns": [],
                    "labels": {},
                    "pc_to_idx": {},
                }
            else:
                continue
        if sline.startswith("."):
            continue
        if re.fullmatch(r"[A-Za-z0-9_.$]+:", sline):
            pending_label = sline[:-1]
            continue

        fm = _FROZEN_INSN_RE.match(raw_line)
        if fm:
            idx = len(cur["insns"])
            lbl = fm.group("label") or pending_label
            if lbl:
                cur["labels"][lbl] = idx
            st = int(fm.group("s"))
            y = fm.group("y") == "Y"
            bar_str = fm.group("bar")[1:]
            r_str = fm.group("r")[1]
            w_str = fm.group("w")[1]
            raw_rest = fm.group("rest").strip()
            clean_rest, smark = _extract_trailing_sched_mark(
                raw_rest, _parse_sched_mark_token(fm.group("mark"))
            )
            cur["insns"].append(
                {
                    "idx": idx,
                    "lineno": lineno,
                    "pc": None,
                    "label": lbl,
                    "stall": st,
                    "y": y,
                    "cubit_y": y,
                    "sched_mark": smark,
                    "hw_stall": max(2, st) if y else st,
                    "has_ctrl": True,
                    "waits": frozenset(int(c) for c in bar_str if c != "-"),
                    "rbar": int(r_str) if r_str != "-" else None,
                    "wbar": int(w_str) if w_str != "-" else None,
                    "pred": fm.group("pred") or "",
                    "op": fm.group("op"),
                    "rest": clean_rest,
                    "raw": False,
                }
            )
            pending_label = None
            continue

        rm = _FROZEN_RAW_RE.match(raw_line)
        if rm:
            idx = len(cur["insns"])
            lbl = rm.group("label") or pending_label
            if lbl:
                cur["labels"][lbl] = idx
            cur["insns"].append(
                {
                    "idx": idx,
                    "lineno": lineno,
                    "pc": None,
                    "label": lbl,
                    "stall": 1,
                    "y": False,
                    "cubit_y": False,
                    "sched_mark": SCHED_MARK_NONE,
                    "hw_stall": 1,
                    "has_ctrl": False,
                    "pred": "",
                    "op": "__RAW__",
                    "rest": rm.group("hex"),
                    "raw": True,
                }
            )
            pending_label = None
            continue

        um = _UNFROZEN_INSN_RE.match(raw_line)
        if um:
            idx = len(cur["insns"])
            lbl = um.group("label") or pending_label
            if lbl:
                cur["labels"][lbl] = idx
            cur["source_format"] = "cubit_unfrozen"
            clean_rest, smark = _extract_trailing_sched_mark(
                (um.group("rest") or "").strip(), SCHED_MARK_NONE
            )
            cur["insns"].append(
                {
                    "idx": idx,
                    "lineno": lineno,
                    "pc": None,
                    "label": lbl,
                    "stall": 1,
                    "y": False,
                    "cubit_y": False,
                    "sched_mark": smark,
                    "hw_stall": 1,
                    "has_ctrl": False,
                    "pred": um.group("pred") or "",
                    "op": um.group("op"),
                    "rest": clean_rest,
                    "raw": False,
                }
            )
            pending_label = None

    if cur is not None:
        entries.append(cur)
    return entries


def parse_sass_entries(text: str) -> list[dict[str, Any]]:
    """Auto-detect and parse either `cuobjdump -sass` or `cubit` frozen/unfrozen SASS."""
    if _CUOBJ_FUNC_RE.search(text) or _CUOBJ_INSN_RE.search(text):
        return _parse_cuobjdump_entries(text)
    return _parse_cubit_entries(text)


def _find_loop_spans(entry: dict[str, Any]) -> list[tuple[int, int]]:
    insns = entry["insns"]
    labels: dict[str, int] = entry["labels"]
    pc_to_idx: dict[int, int] = entry["pc_to_idx"]
    spans: list[tuple[int, int]] = []

    for insn in insns:
        op = insn["op"]
        if not op.startswith(("BRA", "BREAK")):
            continue
        rest = insn["rest"]
        tgt: int | None = None
        # Label targets (cubit or cuobjdump `.L_x_...`)
        for tok in re.findall(r"[.A-Za-z0-9_$]+", rest):
            if tok in labels:
                tgt = labels[tok]
                break
        # Hex PC targets (`BRA 0x240` in cuobjdump)
        if tgt is None and pc_to_idx:
            hm = re.search(r"\b0x([0-9a-fA-F]+)\b", rest)
            if hm:
                pc = int(hm.group(1), 16)
                if pc in pc_to_idx:
                    tgt = pc_to_idx[pc]
        if tgt is not None and tgt <= insn["idx"]:
            spans.append((tgt, insn["idx"]))
    return spans


def _find_loops(entry: dict[str, Any]) -> list[bool]:
    insns = entry["insns"]
    in_loop = [False] * len(insns)
    for start, end in _find_loop_spans(entry):
        for j in range(start, end + 1):
            in_loop[j] = True
    return in_loop


def _analyze_packed_fp32_vec_sources(rest: str) -> tuple[int, bool]:
    """Return `(n_distinct_vec_reg_sources, has_reuse)` for an `FFMA2`/`FMUL2`/`FADD2` operand list.

    Excludes `Rd` (operand 0), uniform registers (`UR*`), `RZ`/`URZ`, constant-bank operands
    (`c[...]`), predicates, and immediates. Only real vector register sources (`R0`, `R1`, ...)
    consume vector register-file read ports.
    """
    parts = [p.strip() for p in rest.split(",") if p.strip()]
    if len(parts) < 4:
        return 0, False
    sources = parts[1:]
    vec_regs: set[str] = set()
    has_reuse = False
    for src in sources:
        if ".reuse" in src.lower():
            has_reuse = True
        m = _VEC_REG_SRC_RE.match(src)
        if m:
            vec_regs.add(m.group(1))
    return len(vec_regs), has_reuse


def _is_sts128_or_stsm4(op_upper: str) -> bool:
    parts = op_upper.split(".")
    base = parts[0]
    mods = set(parts[1:])
    if base == "STS" and bool(mods & {"128", "U128", "B128"}):
        return True
    if base == "STSM" and bool(mods & {"4", "X4"}):
        return True
    return False


def _parse_gpr_dst_and_srcs(
    op_upper: str, rest: str
) -> tuple[set[str], list[tuple[int, str, bool]]]:
    """Parse `(dst_gprs, [(slot, reg, has_reuse), ...])` for scalar GPR RFC & RAW tracking."""
    op_parts = op_upper.split(".")
    base = op_parts[0]
    mods = set(op_parts[1:])
    ops = [p.strip() for p in rest.split(",") if p.strip()]
    if not ops:
        return set(), []

    if base in NO_GPR_DST_OPS or base.endswith("SETP") or (base.startswith("U") and base != "UR2R"):
        # No scalar GPR destination (stores, barriers, branches, uniform ALU).
        return set(), []

    i_start = 0
    while i_start < len(ops) and _PRED_TOK_RE.match(ops[i_start]):
        i_start += 1
    if i_start >= len(ops):
        return set(), []

    dst_regs: set[str] = set()
    dm = _VEC_REG_SRC_RE.match(ops[i_start])
    if dm:
        r_name = dm.group(1)
        if r_name != "RZ":
            r_num = int(r_name[1:])
            if bool(mods & {"128", "U128", "B128"}) or (base == "LDTM" and "X4" in mods):
                width = 4
            elif (
                base in PACKED_FP32_OPS
                or "WIDE" in mods
                or bool(mods & {"64", "U64", "B64"})
                or (base == "CS2R" and "32" not in mods)
            ):
                width = 2
            else:
                width = 1
            for k in range(width):
                dst_regs.add(f"R{r_num + k}")

    src_start = i_start + 1
    while src_start < len(ops) and src_start <= i_start + 2 and _PRED_TOK_RE.match(ops[src_start]):
        src_start += 1

    srcs: list[tuple[int, str, bool]] = []
    for slot_idx, tok in enumerate(ops[src_start:]):
        if slot_idx >= 3:
            break
        sm = _VEC_REG_SRC_RE.match(tok)
        if sm and sm.group(1) != "RZ":
            srcs.append((slot_idx, sm.group(1), ".reuse" in tok.lower()))
    return dst_regs, srcs


def _analyze_imad_wide_conflict(op_upper: str, rest: str, *, y_flag: bool, has_ctrl: bool) -> str | None:
    """Detect RD7 #024 IMAD.WIDE same-parity (EE/OO) or src0/1==src2 non-dedup RF bank conflicts."""
    op_parts = op_upper.split(".")
    if op_parts[0] != "IMAD" or "WIDE" not in op_parts[1:]:
        return None
    ops = [p.strip() for p in rest.split(",") if p.strip()]
    if len(ops) < 3:
        return None
    src_start = 1
    if src_start < len(ops) and _PRED_TOK_RE.match(ops[src_start]):
        src_start += 1
    src_ops = ops[src_start:]
    if len(src_ops) < 2:
        return None

    def _parse_src(tok: str) -> tuple[str | None, bool]:
        m = _VEC_REG_SRC_RE.match(tok)
        if not m or m.group(1) == "RZ":
            return None, False
        eff_reuse = (".reuse" in tok.lower()) and not (has_ctrl and y_flag)
        return m.group(1), eff_reuse

    r0, ru0 = _parse_src(src_ops[0])
    r1, ru1 = _parse_src(src_ops[1])
    r2, _ = _parse_src(src_ops[2]) if len(src_ops) >= 3 else (None, False)

    if r0 is not None and r1 is not None and r0 != r1:
        if (int(r0[1:]) % 2) == (int(r1[1:]) % 2) and not (ru0 or ru1):
            parity = "EE" if (int(r0[1:]) % 2 == 0) else "OO"
            return f"same-parity {parity} ({r0}, {r1})"
    if r2 is not None:
        r2_n = int(r2[1:])
        r2_pair = {f"R{r2_n}", f"R{r2_n + 1}"}
        if (r0 in r2_pair and not ru0) or (r1 in r2_pair and not ru1):
            hit = r0 if (r0 in r2_pair and not ru0) else r1
            return f"src==src2_pair ({hit} vs {r2}:R{r2_n + 1})"
    return None


def _analyze_urf_quad_sources(op_upper: str, rest: str) -> set[int]:
    """Return distinct 128-bit-aligned URF quad indices `{UR_i >> 2}` read by a uniform ALU op."""
    base = op_upper.split(".")[0]
    if base not in UNIFORM_MULTI_SRC_ALU_OPS:
        return set()
    ops = [p.strip() for p in rest.split(",") if p.strip()]
    if len(ops) < 3:
        return set()
    src_start = 1
    if src_start < len(ops) and _PRED_TOK_RE.match(ops[src_start]):
        src_start += 1
    quads: set[int] = set()
    for tok in ops[src_start:]:
        m = _UR_REG_SRC_RE.match(tok)
        if m:
            ur = m.group(1).upper()
            if ur != "URZ":
                quads.add(int(ur[2:]) >> 2)
    return quads


def _parse_uniform_defs(op_upper: str, rest: str) -> tuple[set[str], set[str]]:
    """Return `(dst_urs, dst_ups)` written by a uniform SASS instruction."""
    parts = op_upper.split(".")
    base = parts[0]
    mods = set(parts[1:])
    ops = [p.strip() for p in rest.split(",") if p.strip()]
    if not ops:
        return set(), set()

    dst_urs: set[str] = set()
    dst_ups: set[str] = set()
    if base in UPRED_PRODUCERS:
        for tok in ops[:2]:
            t = tok.lstrip("!").upper()
            if re.fullmatch(r"UP\d+", t):
                dst_ups.add(t)
        return dst_urs, dst_ups

    if base in ("UMOV", "R2UR", "S2UR", "CS2UR", "LDCU", "ULDC") or base in UDP_ALU_PRODUCERS:
        for idx_tok, tok in enumerate(ops[:2]):
            t = tok.lstrip("!").upper()
            if re.fullmatch(r"UR\d+", t):
                n = int(t[2:])
                width = 4 if bool(mods & {"128", "U128", "B128"}) else (2 if bool(mods & {"64", "U64", "B64"}) else 1)
                for off in range(width):
                    dst_urs.add(f"UR{n + off}")
                break
            if idx_tok == 0 and re.fullmatch(r"UP\d+", t):
                dst_ups.add(t)
        if len(ops) >= 2 and base in UDP_ALU_PRODUCERS:
            t1 = ops[1].lstrip("!").upper()
            if re.fullmatch(r"UP\d+", t1):
                dst_ups.add(t1)
    return dst_urs, dst_ups


def _tcgen05_ur_up_requirements(pred: str, rest: str) -> list[tuple[str, str]]:
    """Collect `(reg_key, tier)` requirements from BOTH `@UPx` pred guard AND operands on `UTC*`."""
    tier_prio = {"guard": 4, "acc": 3, "gdesc": 2, "tmem": 1}
    reqs: dict[str, str] = {}

    def _add(reg: str, tier: str) -> None:
        prev = reqs.get(reg)
        if prev is None or tier_prio[tier] > tier_prio[prev]:
            reqs[reg] = tier

    gm = _GUARD_UP_RE.match(pred.strip())
    if gm:
        _add(gm.group(1).upper(), "guard")
    for um in _UP_OPERAND_RE.finditer(rest):
        _add(um.group(1).upper(), "acc")
    for dm in _GDESC_UR_RE.finditer(rest):
        u = int(dm.group(1)[2:])
        _add(f"UR{u}", "gdesc")
        _add(f"UR{u + 1}", "gdesc")
    for tm in _TMEM_UR_RE.finditer(rest):
        u = int(tm.group(1)[2:])
        _add(f"UR{u}", "tmem")
    return list(reqs.items())


def _parse_all_gpr_srcs(op_upper: str, rest: str) -> set[str]:
    """Return all scalar GPRs (`R0`, `R1`, ...) read as source operands (including stores/SETP/brackets)."""
    op_parts = op_upper.split(".")
    base = op_parts[0]
    mods = set(op_parts[1:])
    ops = [p.strip() for p in rest.split(",") if p.strip()]
    if not ops:
        return set()

    has_gpr_dst = not (
        base in NO_GPR_DST_OPS
        or base.endswith("SETP")
        or (base.startswith("U") and base != "UR2R")
    )
    i_start = 0
    while i_start < len(ops) and _PRED_TOK_RE.match(ops[i_start]):
        i_start += 1
    src_start = i_start + 1 if (has_gpr_dst and i_start < len(ops) and _VEC_REG_SRC_RE.match(ops[i_start])) else i_start

    srcs: set[str] = set()
    for tok in ops[src_start:]:
        for rm in re.finditer(r"(?<![A-Za-z0-9_])(R\d+)(?:\.(64))?\b", tok):
            r_name = rm.group(1)
            r_num = int(r_name[1:])
            srcs.add(r_name)
            if rm.group(2) == "64":
                srcs.add(f"R{r_num + 1}")
        # Multi-reg store payload (e.g. STS.64 [R0], R4 reads R4 & R5)
        if base in ("STS", "STG", "STL", "ST") and "[" not in tok:
            sm = _VEC_REG_SRC_RE.match(tok)
            if sm and sm.group(1) != "RZ":
                rn = int(sm.group(1)[1:])
                w = 4 if bool(mods & {"128", "U128", "B128", "256"}) else (2 if bool(mods & {"64", "U64", "B64"}) else 1)
                for off in range(w):
                    srcs.add(f"R{rn + off}")
    return srcs


def _parse_int_imm(tok: str) -> int | None:
    t = tok.strip()
    if _INT_IMM_RE.fullmatch(t):
        return int(t, 0)
    return None


def _parse_bar_id_and_count(op_upper: str, rest: str) -> tuple[int | None, bool]:
    """Return `(bar_id, has_explicit_count)` for `BAR.SYNC*` / `BAR.RED*` instructions."""
    parts = op_upper.split(".")
    if not parts or parts[0] != "BAR":
        return None, False
    sub = parts[1] if len(parts) > 1 else ""
    if sub not in ("SYNC", "RED"):
        return None, False
    ops = [p.strip() for p in rest.split(",") if p.strip()]
    if not ops:
        return None, False
    # BAR.RED.<OP> [Rd,] [Pdst,] bar_id [, count], pred_src
    # BAR.SYNC[.DEFER_BLOCKING] bar_id [, count]
    if sub == "SYNC":
        bar_id = _parse_int_imm(ops[0])
        return bar_id, (len(ops) >= 2)
    # BAR.RED.*: drop leading destination register/predicate operands and trailing predicate source
    idx = 0
    while idx < len(ops) and (
        _VEC_REG_SRC_RE.match(ops[idx]) or ops[idx].upper() == "RZ" or _PRED_TOK_RE.match(ops[idx])
    ):
        idx += 1
    bar_id = _parse_int_imm(ops[idx]) if idx < len(ops) else None
    rem = ops[idx + 1 :]
    # Trailing operand(s) that are predicate tokens (`P0`, `!P0`, `PT`) are reduction inputs, not counts
    count_toks = [t for t in rem if not _PRED_TOK_RE.match(t)]
    return bar_id, (len(count_toks) >= 1)


def _parse_carry_pred_io(op_upper: str, rest: str) -> tuple[set[str], set[str]]:
    """Return `(carry_dst_preds, carry_src_preds)` (`P0..P6`) for `IADD3`/`IADD`/`IMAD` carry ops."""
    parts = op_upper.split(".")
    base = parts[0]
    mods = set(parts[1:])
    if base not in ("IADD3", "IADD", "IMAD"):
        return set(), set()
    ops = [p.strip() for p in rest.split(",") if p.strip()]
    if len(ops) < 2:
        return set(), set()

    carry_dst: set[str] = set()
    src_start = 1
    # Leading carry-out predicates appear immediately after Rd (before GPR/imm sources):
    # e.g. `IADD3 R4, P0, R2, R3, RZ` or `IADD3 R4, P0, PT, R2, R3, RZ`.
    while src_start < len(ops) and src_start <= 2 and _PRED_TOK_RE.match(ops[src_start]):
        m_p = re.fullmatch(r"!?P([0-6])", ops[src_start].upper())
        if m_p:
            carry_dst.add(f"P{m_p.group(1)}")
        src_start += 1

    carry_src: set[str] = set()
    if "X" in mods:
        for tok in ops[src_start:]:
            m_p = re.fullmatch(r"!?P([0-6])", tok.upper())
            if m_p:
                carry_src.add(f"P{m_p.group(1)}")
    return carry_dst, carry_src


def _parse_imad_hi_rc(op_upper: str, rest: str) -> str | None:
    """Return 3rd source GPR `Rc` (e.g. `R7`) for `IMAD.HI*`, or `None` if `RZ`/imm/absent."""
    parts = op_upper.split(".")
    if parts[0] != "IMAD" or "HI" not in parts[1:]:
        return None
    ops = [p.strip() for p in rest.split(",") if p.strip()]
    if len(ops) < 4:
        return None
    src_start = 1
    while src_start < len(ops) and src_start <= 2 and _PRED_TOK_RE.match(ops[src_start]):
        src_start += 1
    src_ops = ops[src_start:]
    if len(src_ops) < 3:
        return None
    m = _VEC_REG_SRC_RE.match(src_ops[2])
    if not m or m.group(1).upper() == "RZ":
        return None
    return m.group(1).upper()


def _format_loc(insn: dict[str, Any]) -> str:
    if insn["pc"] is not None:
        return f"0x{insn['pc']:04x} (line {insn['lineno']})"
    return f"@{insn['idx']} (line {insn['lineno']})"


def audit_parsed_entry(
    entry: dict[str, Any],
    *,
    b2b_ex2_stall_threshold: int = 6,
    scalar_fp32_loop_threshold: int = 32,
    ffma2_no_reuse_loop_threshold: int = 4,
    ldg128_loop_threshold: int = 4,
    rlvr_deterministic: bool = False,
    setmaxnreg_spill_threshold: int = 16,
    ldl_stl_loop_threshold: int = 16,
    acollector_missing_mma_threshold: int = 4,
    l1_icache_budget_bytes: int = B300_L1_ICACHE_BYTES,
) -> KernelAuditResult:
    """Audit a single parsed kernel entry against the B300 (`sm_103a`) silicon laws."""
    insns: list[dict[str, Any]] = entry["insns"]
    n = len(insns)
    loop_spans = _find_loop_spans(entry)
    in_loop = [False] * n
    innermost_loop: list[tuple[int, int] | None] = [None] * n
    for start, end in loop_spans:
        span_len = end - start
        for j in range(start, end + 1):
            in_loop[j] = True
            prev = innermost_loop[j]
            if prev is None or span_len < (prev[1] - prev[0]):
                innermost_loop[j] = (start, end)

    # Assign basic-block ids
    bb_id = [0] * n
    cur_bb = 0
    for i, insn in enumerate(insns):
        if insn["label"] is not None and i > 0:
            cur_bb += 1
        bb_id[i] = cur_bb
        if insn["op"].startswith(("BRA", "BRX", "EXIT", "RET", "BSYNC")):
            cur_bb += 1

    findings: list[AuditFinding] = []
    entry_name = str(entry["entry"])

    scalar_fp32_loop = 0
    packed_fp32_loop = 0
    scalar_fp32_all = 0
    packed_fp32_all = 0
    mufu_ex2_f32 = 0
    mufu_ex2_bf16_f16 = 0
    mufu_ex2_b2b_s6 = 0
    ldtm_32x32b = 0
    ldtm_16x256b = 0
    ldtm_16x32b_split = 0
    sttm_16x256b = 0
    sttm_32x32b = 0
    ldtm_max_stat = 0
    shfl_bfly_fmnmx = 0
    credux_max_f32 = 0
    ffma2_haz_d1_arith = 0
    ffma2_haz_d1_mov = 0
    ffma2_3vec_no_reuse_loop = 0
    ffma2_3vec_with_reuse_loop = 0
    first_ffma2_no_reuse_idx: int | None = None
    tcgen05_mma_loop = 0
    ldg_128_loop = 0
    ldg_256_loop = 0
    utmaldg_loop = 0
    first_ldg128_loop_idx: int | None = None

    loop_utccp_indices: dict[tuple[int, int], list[int]] = collections.defaultdict(list)
    loop_mma_counts: dict[tuple[int, int], int] = collections.defaultdict(int)
    loop_mma_first_idx: dict[tuple[int, int], int] = {}
    loop_acollector_ops: dict[tuple[int, int], int] = collections.defaultdict(int)
    loop_2cta_mma_counts: dict[tuple[int, int], int] = collections.defaultdict(int)
    loop_lds128_indices: dict[tuple[int, int], list[int]] = collections.defaultdict(list)

    utcomma_k96 = 0
    acollector_keep = 0
    acollector_reuse = 0
    acollector_commit_flush = 0
    two_cta_mma_loop = 0
    usetmaxnreg_ops = 0
    ldl_total = 0
    stl_total = 0
    ldl_stl_loop = 0
    first_ldl_stl_loop_idx: int | None = None
    first_usetmaxnreg_idx: int | None = None

    # Track uniform register constants for UTCOMMA bit-31 (`k_size=1` / `K=96`) detection.
    ureg_consts: dict[str, int] = {}
    # Track explicit L2 policy descriptors (`desc[URk]` from `createpolicy` 0x16f/0x14f/0x12f)
    # vs default stream descriptors (`LDCU.64 URk, c[0x0][...]`).
    explicit_policy_desc_bases: set[str] = set()
    default_stream_desc_bases: set[str] = set()
    policy_hi_candidates: set[str] = set()
    # Track active `.A_KEEP` collector state within a basic block / inner loop.
    a_keep_active = False
    commit_after_keep_idx: int | None = None
    prev_bb = -1

    # RD5-RD6 trackers (Laws 15-21)
    acqbulk_indices = [idx for idx, ins in enumerate(insns) if ins["op"].upper() == "ACQBULK"]
    first_acqbulk_idx: int | None = acqbulk_indices[0] if acqbulk_indices else None
    pdl_ldg_const_before_acqbulk = 0
    first_pdl_ldg_const_idx: int | None = None
    defer_bar_idx: int | None = None
    bar_defer_timer_slip_past = 0
    prev_sts128_idx: int | None = None
    b2b_sts128_pairs = 0
    first_b2b_sts128_idx: int | None = None
    ldg_ltc256b_ops = 0
    first_ldg_ltc256b_idx: int | None = None
    ldg_bare_na128_ops = 0
    ldg_bare_cs128_ops = 0
    first_ldg_bare_na128_idx: int | None = None
    last_ex2_idx: int | None = None
    mufu_ex2_rcp_pairs = 0
    first_mufu_ex2_rcp_idx: int | None = None
    text_bytes = (int(insns[-1]["pc"]) + 16) if (insns and insns[-1]["pc"] is not None) else (n * 16)

    # RD7 trackers (Laws 22-29: #024 RF/RFC/URF/MOV/IMAD.WIDE & #025 async fences/STTM/CCTL.IVALL)
    rfc_state: dict[tuple[int, int], dict[str, Any]] = {}
    rfc_zero_write_snoop_hazards = 0
    sts_unviewed_idx: int | None = None
    sts_saw_membar_only = False
    sts_to_async_missing_fence_view = 0
    saw_sttm_in_bb = False
    hoist_arrive_idx: int | None = None
    sttm_hoisted_syncs_arrive = 0
    membar_sc_sys_idx: int | None = None
    saw_errbar_since_sc_sys = False
    fence_proxy_alias_ops = 0
    cctl_ivall_in_loop = 0
    first_cctl_ivall_loop_idx: int | None = None
    atomg_dead_dst_ops = 0
    first_atomg_dead_dst_idx: int | None = None
    imad_wide_same_parity_ops = 0
    first_imad_wide_conflict_idx: int | None = None
    first_imad_wide_conflict_desc = ""
    urf_128b_quad_conflicts = 0
    first_urf_quad_idx: int | None = None
    max_urf_quads_seen = 0
    mov_def_gaps: dict[str, tuple[int, int]] = {}
    mov_pipe_flip_hazards = 0

    # RD9 trackers (Laws 30-33: Y1@S>=12, 5-tier tcgen05 UR/UP latency, PDL fence before PREEXIT, non-FTZ ex2)
    y1_stall_ge12_hazards = 0
    tcgen05_ur_up_latency_hazards = 0
    last_gpu_fence_idx: int | None = None
    pdl_redundant_fence_preexit = 0
    nonftz_ex2_wrappers = 0

    # RD10-RD12 trackers (Laws 34-43)
    bar_defer_stall_lt8 = 0
    cctl_rml2_ops = 0
    umemsets_non_urz_ops = 0
    umemsets_unviewed_idx: int | None = None
    umemsets_missing_fence_view = 0
    utccp_uncommitted_idx: int | None = None
    utccp_ldtm_raw_hazards = 0
    two_cta_mma_uncommitted_idx: int | None = None
    two_cta_sb_war_hazards = 0
    two_cta_multiwarp_allocs = 0
    b300_bra_stall_lt4 = 0
    pending_sb = [0] * 6
    sb_overflow_54_hazards = 0
    atoms_cast_spin_ops = 0
    atoms_popc_cliff_ops = 0
    tma_smem_bit17_conflicts = 0
    mufu_packed_non_ex2_traps = 0
    loop_tma_g2s_offs: dict[tuple[int, int], list[tuple[int, int]]] = collections.defaultdict(list)
    loop_tma_s2g_offs: dict[tuple[int, int], list[tuple[int, int]]] = collections.defaultdict(list)
    loop_warp_sts_offs: dict[tuple[int, int], list[tuple[int, int]]] = collections.defaultdict(list)
    loop_warp_lds_offs: dict[tuple[int, int], list[tuple[int, int]]] = collections.defaultdict(list)

    # RD13 trackers (Laws 44-51)
    cs2r64_stall_lt6_hazards = 0
    cs2r64_defs: dict[str, tuple[int, int, str]] = {}  # reg -> (prod_idx, accum_stall, "lo"|"hi")
    reg_consts: dict[str, int] = {}
    cs2ur_b300_traps = 0
    bar0_full_idx: int | None = None
    bar0_partial_indices: list[int] = []
    bar0_partial_count_traps = 0
    saw_pc_gate_for_usetmaxnreg = False
    saw_bar0_before_usetmaxnreg = False
    usetmaxnreg_ungated_spins = 0
    usetmaxnreg_role_counts: list[tuple[int, int]] = []
    three_wg_ctapool_504_violations = 0
    tma_smem_align_128b_traps = 0
    tma_swizzle_0x080_warnings = 0
    mbar_expect_tx_20bit_traps = 0
    tma_neg_coord_store_traps = 0
    utmaldg_w128_offsets: list[tuple[int, int | None]] = []
    utmaldg_w128_sparse_stride_warns = 0
    tcgen05_alloc_ncols: list[tuple[int, int]] = []
    saw_relinquish_alloc_permit = False
    tcgen05_missing_relinquish_warns = 0

    # RD14 trackers (Laws 52-61: deferred-bar d>=6, BAR [EX], dual-EX async proxy, FIRST_N 53->54,
    # SUST->TLD stale L1, P0-carry S05, IMAD.HI odd Rc, IMAD.WIDE Rd_hi S04, UDP bitops, unpadded DFMA)
    defer_bar_arm_idx: int | None = None
    defer_bar_own_stall = 0
    defer_bar_cum_d = 0
    bar_defer_arm_d6_hazards = 0
    bar_exempt_clobber_hazards = 0
    fence_view_exempt_idx: int | None = None
    async_proxy_dual_exempt_hazards = 0
    pending_sb_loads = [0] * 6
    sb_first_n_reported: set[int] = set()
    sb_first_n_53_freezes = 0
    first_sust_idx: int | None = None
    saw_cctl_after_sust = False
    saw_membar_after_sust = False
    sust_to_tld_stale_l1_hazards = 0
    carry_pred_defs: dict[str, tuple[int, str, int]] = {}  # pred -> (prod_idx, prod_kind, accum_stall)
    p0_carry_stall_hazards = 0
    imad_hi_odd_rc_traps = 0
    imad_wide_rdhi_defs: dict[str, tuple[int, int]] = {}  # Rd+1 -> (prod_idx, accum_stall)
    imad_wide_rdhi_s04_hazards = 0
    sfu_bitops_ops = 0
    first_sfu_bitop_idx: int | None = None
    udp_bitops_ops = 0
    dfma_ops = 0
    dfma_padded_ops = 0
    first_dfma_padded_idx: int | None = None
    max_dfma_pad_cycles = 0

    ex2_indices: list[int] = []
    loop_hw_cycles = 0

    for i, insn in enumerate(insns):
        op = insn["op"]
        op_parts = op.split(".")
        base = op_parts[0]
        rest = insn["rest"]
        op_upper = op.upper()
        rest_upper = rest.upper()
        full_upper = f"{op_upper} {rest_upper}"
        il = in_loop[i]
        if il:
            loop_hw_cycles += int(insn["hw_stall"])

        if bb_id[i] != prev_bb:
            prev_bb = bb_id[i]
            defer_bar_idx = None
            defer_bar_arm_idx = None
            defer_bar_own_stall = 0
            defer_bar_cum_d = 0
            fence_view_exempt_idx = None
            prev_sts128_idx = None
            last_ex2_idx = None
            rfc_state.clear()
            sts_unviewed_idx = None
            sts_saw_membar_only = False
            saw_sttm_in_bb = False
            hoist_arrive_idx = None
            membar_sc_sys_idx = None
            saw_errbar_since_sc_sys = False
            mov_def_gaps.clear()
            last_gpu_fence_idx = None
            umemsets_unviewed_idx = None
            utccp_uncommitted_idx = None
            two_cta_mma_uncommitted_idx = None
            cs2r64_defs.clear()
            reg_consts.clear()
            carry_pred_defs.clear()
            imad_wide_rdhi_defs.clear()
            # Preserve A-Collector tracking within the same innermost loop, reset across unrelated BBs.
            if i == 0 or innermost_loop[i] is None or innermost_loop[i] != innermost_loop[i - 1]:
                a_keep_active = False
                commit_after_keep_idx = None

        # Track UMOV/MOV/LDCU/USHF/ULOP3 register constants & L2 cache-hint descriptors.
        if base == "UMOV":
            um_m = re.match(r"^(UR\d+)\s*,\s*(-?0x[0-9a-fA-F]+|-?\d+)\s*$", rest.strip(), re.IGNORECASE)
            if um_m:
                ur_dst = um_m.group(1).upper()
                imm_str = um_m.group(2)
                ureg_consts[ur_dst] = int(imm_str, 0)
                ur_num = int(ur_dst[2:])
                if _POLICY_HI_IMM_RE.match(imm_str) and (ur_num % 2 == 1):
                    policy_hi_candidates.add(ur_dst)
                    base_ur = f"UR{ur_num - 1}"
                    if len(imm_str) >= 10:  # e.g. 0x16f00000 directly in high UR
                        explicit_policy_desc_bases.add(base_ur)
                        default_stream_desc_bases.discard(base_ur)
            else:
                dst_m = re.match(r"^(UR\d+)\b", rest.strip(), re.IGNORECASE)
                if dst_m:
                    ureg_consts.pop(dst_m.group(1).upper(), None)
        elif base == "MOV":
            mv_m = re.match(r"^(R\d+)\s*,\s*(-?0x[0-9a-fA-F]+|-?\d+)\s*$", rest.strip(), re.IGNORECASE)
            if mv_m:
                reg_consts[mv_m.group(1).upper()] = int(mv_m.group(2), 0)
            else:
                dst_m = re.match(r"^(R\d+)\b", rest.strip(), re.IGNORECASE)
                if dst_m:
                    reg_consts.pop(dst_m.group(1).upper(), None)
        elif base == "LDCU":
            dst_m = re.match(r"^(UR\d+)\b", rest.strip(), re.IGNORECASE)
            if dst_m:
                ur_dst = dst_m.group(1).upper()
                ureg_consts.pop(ur_dst, None)
                if "64" in op_parts[1:] and "C[0X0]" in rest_upper:
                    default_stream_desc_bases.add(ur_dst)
                    explicit_policy_desc_bases.discard(ur_dst)
        elif base in ("USHF", "ULOP3"):
            dst_m = re.match(r"^(UR\d+)\b", rest.strip(), re.IGNORECASE)
            if dst_m:
                ur_dst = dst_m.group(1).upper()
                ureg_consts.pop(ur_dst, None)
                ur_num = int(ur_dst[2:])
                if (ur_num % 2 == 1) and (
                    (base == "USHF" and "0X14" in rest_upper) or ur_dst in policy_hi_candidates
                ):
                    base_ur = f"UR{ur_num - 1}"
                    explicit_policy_desc_bases.add(base_ur)
                    default_stream_desc_bases.discard(base_ur)
        elif base.startswith("U") and base not in ("UTCHMMA", "UTCQMMA", "UTCOMMA", "UTCMMA", "UTCBAR", "UTCCOMMIT"):
            dst_m = re.match(r"^(UR\d+)\b", rest.strip(), re.IGNORECASE)
            if dst_m:
                ureg_consts.pop(dst_m.group(1).upper(), None)

        # Law 15: PDL LDG.*.CONSTANT issued before ACQBULK (griddepcontrol.wait)
        if (
            first_acqbulk_idx is not None
            and i < first_acqbulk_idx
            and base == "LDG"
            and "CONSTANT" in op_parts[1:]
        ):
            pdl_ldg_const_before_acqbulk += 1
            if first_pdl_ldg_const_idx is None:
                first_pdl_ldg_const_idx = i

        # Law 16 + Law 34 (RD11) + Law 52 (RD14 KK-1): BAR.SYNC.DEFER_BLOCKING cumulative d >= 6 arming
        # across intervening Class-0 ALU spacers (preserving >= S08 before MEMBAR.SC.CTA; [S00, Y=0] is
        # a hard drain), plus CS2R/CS2UR timer slip-past detection.
        if defer_bar_arm_idx is not None:
            if base in DEFER_BAR_CLASS123_OPS:
                bar_ins = insns[defer_bar_arm_idx]
                if base == "MEMBAR" and defer_bar_own_stall < 8 and defer_bar_cum_d < 8:
                    bar_defer_stall_lt8 += 1
                    findings.append(
                        AuditFinding(
                            law_id="BAR_DEFER_BLOCKING_STALL_LT8",
                            severity="error",
                            entry=entry_name,
                            insn_index=defer_bar_arm_idx,
                            location=_format_loc(bar_ins),
                            opcode=bar_ins["op"],
                            message=(
                                f"BAR.SYNC.DEFER_BLOCKING carries S{defer_bar_own_stall:02d} (< S08) before "
                                f"{op} on B300 (sm_103a); RD11 proved even BAR.SYNC.DEFER_BLOCKING [Y:S01] + "
                                "MEMBAR.SC.CTA still bypasses by 8,101 cycles — require >= S08 ([Y:S08] or "
                                "[-:S08]) before MEMBAR.SC.CTA / timer / shared reads."
                            ),
                        )
                    )
                if defer_bar_cum_d < 6:
                    bar_defer_arm_d6_hazards += 1
                    findings.append(
                        AuditFinding(
                            law_id="BAR_DEFER_ARM_D6",
                            severity="error",
                            entry=entry_name,
                            insn_index=i,
                            location=_format_loc(insn),
                            opcode=f"{bar_ins['op']} -> {op}",
                            message=(
                                f"RD14 P0 (KK-1): BAR.SYNC.DEFER_BLOCKING at {_format_loc(bar_ins)} reaches "
                                f"Class 1-3 op {op} at cumulative issue distance d={defer_bar_cum_d}c (< 6c "
                                "arming floor); S=5 and S=1+sp=4 (d=5) slip 99.5-99.9% across yielding "
                                "companions on B300 (d >= 6 = 0/192,400 slips; [S00, Y=0] hard drain exempt; "
                                "preserve >= S08 before MEMBAR.SC.CTA)."
                            ),
                        )
                    )
                defer_bar_arm_idx = None
                defer_bar_own_stall = 0
                defer_bar_cum_d = 0
            else:
                defer_bar_cum_d += max(1, int(insn["stall"])) if insn["has_ctrl"] else 1

        if op_upper.startswith("BAR.SYNC.DEFER_BLOCKING"):
            if insn["has_ctrl"]:
                bar_st = int(insn["stall"])
                is_hard_drain_s00_y0 = (bar_st == 0) and (not insn.get("cubit_y", False))
                if not is_hard_drain_s00_y0:
                    defer_bar_arm_idx = i
                    defer_bar_own_stall = bar_st
                    defer_bar_cum_d = bar_st
                else:
                    defer_bar_arm_idx = None
                    defer_bar_own_stall = 0
                    defer_bar_cum_d = 0
            defer_bar_idx = i
        elif defer_bar_idx is not None:
            if base in ("CS2R", "CS2UR"):
                bar_defer_timer_slip_past += 1
                findings.append(
                    AuditFinding(
                        law_id="BAR_DEFER_BLOCKING_TIMER_SLIP_PAST",
                        severity="error",
                        entry=entry_name,
                        insn_index=i,
                        location=_format_loc(insn),
                        opcode=f"{insns[defer_bar_idx]['op']} -> {op}",
                        message=(
                            "CS2R/CS2UR issued after BAR.SYNC.DEFER_BLOCKING without an intervening "
                            "mio_pipe or cbu_pipe op silently executes before the barrier releases "
                            "(corrupting clock64/%globaltimer by the full barrier skew); insert "
                            "__threadfence_block() (MEMBAR.SC.CTA) with BAR.SYNC.DEFER_BLOCKING >= S08."
                        ),
                    )
                )
                defer_bar_idx = None
            elif base in DEFER_BLOCKING_FORCE_OPS or base == "BAR":
                defer_bar_idx = None

        # Law 53 (RD14 P0 KK-3): BAR.* carrying EXEMPT (bits[124:122] == 0b101) clobbers 1-bit pending_bar latch
        # (SYNCS.ARRIVE [EX] is 100% hardware-disjoint & safe: 0/444 stale!).
        if base == "BAR" and int(insn.get("sched_mark", SCHED_MARK_NONE)) == SCHED_MARK_EXEMPT:
            bar_exempt_clobber_hazards += 1
            findings.append(
                AuditFinding(
                    law_id="BAR_EXEMPT_PENDING_CLOBBER",
                    severity="error",
                    entry=entry_name,
                    insn_index=i,
                    location=_format_loc(insn),
                    opcode=op,
                    message=(
                        f"RD14 P0 (KK-3): {op} carries bits[124:122]=0b101 (EXEMPT), clobbering the SM's "
                        "1-bit pending_bar latch (444/444 stale on BAR.SYNC/BAR.RED; BAR.ARV [EX] clobbers "
                        "exact N-1 non-completing warps). NEVER mark BAR.* with EXEMPT (SYNCS.ARRIVE [EX] "
                        "uses a disjoint SMEM mbarrier engine and is 0/444 safe)."
                    ),
                )
            )

        # Law 54 (RD14 P0 KK-4): Dual-EXEMPT FENCE.VIEW.ASYNC.S [EX] + UBLKCP*/UTMA* [EX] lacking MEMBAR.ALL.CTA
        if op_upper.startswith("FENCE.VIEW.ASYNC.S"):
            if int(insn.get("sched_mark", SCHED_MARK_NONE)) == SCHED_MARK_EXEMPT:
                fence_view_exempt_idx = i
            else:
                fence_view_exempt_idx = None
        elif base == "MEMBAR":
            fence_view_exempt_idx = None
        elif (
            base in ASYNC_PROXY_DUAL_EXEMPT_CONSUMERS
            and int(insn.get("sched_mark", SCHED_MARK_NONE)) == SCHED_MARK_EXEMPT
            and fence_view_exempt_idx is not None
        ):
            async_proxy_dual_exempt_hazards += 1
            fv_ins = insns[fence_view_exempt_idx]
            findings.append(
                AuditFinding(
                    law_id="ASYNC_PROXY_DUAL_EXEMPT",
                    severity="error",
                    entry=entry_name,
                    insn_index=i,
                    location=_format_loc(insn),
                    opcode=f"{fv_ins['op']} [EX] -> {op} [EX]",
                    message=(
                        f"RD14 P0 (KK-4): Both FENCE.VIEW.ASYNC.S (at {_format_loc(fv_ins)}) and {op} "
                        "carry EXEMPT (bits[124:122]=0b101) without an intervening MEMBAR.ALL.CTA (Class-3 "
                        "BBBB wall), causing 444/444 (100%) stale async-proxy reads (-5,630c); keep "
                        "MEMBAR.ALL.CTA or remove EXEMPT from at least one of the two instructions."
                    ),
                )
            )
            fence_view_exempt_idx = None

        # Law 17 (RD12 update): Back-to-back STS.128 / STSM.*.4 B300 hardwired 7/8 (112.0 B/cy/SM, Q_hw=14)
        # store throttle. Exempt 1:1 LDS+STS interleave (hides 7/8 throttle to 127.99 B/cy on B300).
        if _is_sts128_or_stsm4(op_upper):
            if prev_sts128_idx is not None and (i - prev_sts128_idx) <= 2:
                b2b_sts128_pairs += 1
                if first_b2b_sts128_idx is None:
                    first_b2b_sts128_idx = prev_sts128_idx
            prev_sts128_idx = i
        elif base in ("LDS", "LDSM"):
            prev_sts128_idx = None

        # Law 18 & 19: LDG.*.LTC256B over-fetch & bare LDG.E.{NA,CS}.{64,128} 1-way .EF / HBM3e spill trap (RD8 Note #028)
        if base == "LDG":
            ldg_mods = set(op_upper.split(".")[1:])
            if "LTC256B" in ldg_mods:
                ldg_ltc256b_ops += 1
                if first_ldg_ltc256b_idx is None:
                    first_ldg_ltc256b_idx = i
            if (
                bool(ldg_mods & {"NA", "CS"})
                and bool(ldg_mods & {"128", "U128", "B128", "64", "U64", "B64"})
                and not bool(ldg_mods & {"ENL2", "EFL2", "ELL2"})
            ):
                dm = _DESC_UR_RE.search(rest)
                if dm is None or dm.group(1).upper() in default_stream_desc_bases:
                    ldg_bare_na128_ops += 1
                    if "CS" in ldg_mods:
                        ldg_bare_cs128_ops += 1
                    if first_ldg_bare_na128_idx is None:
                        first_ldg_bare_na128_idx = i

        # Law 21: 2-MUFU EX2 + RCP elementwise SiLU/GELU anti-pattern (excluding warp-reduced softmax)
        if base in WARP_REDUCE_OPS:
            last_ex2_idx = None
        elif op_upper.startswith("MUFU.EX2"):
            last_ex2_idx = i
        elif op_upper.startswith("MUFU.RCP"):
            if last_ex2_idx is not None and (i - last_ex2_idx) <= 8:
                mufu_ex2_rcp_pairs += 1
                if first_mufu_ex2_rcp_idx is None:
                    first_mufu_ex2_rcp_idx = last_ex2_idx
                last_ex2_idx = None

        # Law 13 & 14 counters: USETMAXREG and LDL/STL local-memory spills.
        if base == "USETMAXREG":
            usetmaxnreg_ops += 1
            if first_usetmaxnreg_idx is None:
                first_usetmaxnreg_idx = i
        elif base == "LDL":
            ldl_total += 1
            if il:
                ldl_stl_loop += 1
                if first_ldl_stl_loop_idx is None:
                    first_ldl_stl_loop_idx = i
        elif base == "STL":
            stl_total += 1
            if il:
                ldl_stl_loop += 1
                if first_ldl_stl_loop_idx is None:
                    first_ldl_stl_loop_idx = i

        # Law 10: RLVR_K96_DIVERGENCE on UTCOMMA K=96 / k_size=1 (idesc bit 31 == 1).
        if base == "UTCOMMA":
            is_k96 = (
                "K96" in op_upper
                or "K=96" in rest_upper
                or "K_SIZE=1" in rest_upper
                or bool(re.search(r"\b0X[89A-F][0-9A-F]{7}\b", rest_upper))
            )
            if not is_k96:
                for ur_tok in re.findall(r"\bUR\d+\b", rest_upper):
                    if ur_tok in ureg_consts and (ureg_consts[ur_tok] & 0x80000000) != 0:
                        is_k96 = True
                        break
            if is_k96:
                utcomma_k96 += 1
                findings.append(
                    AuditFinding(
                        law_id="RLVR_K96_DIVERGENCE",
                        severity="error" if rlvr_deterministic else "info",
                        entry=entry_name,
                        insn_index=i,
                        location=_format_loc(insn),
                        opcode=op,
                        message=(
                            "UTCOMMA K=96 (k_size=1) executes as a single unified 36-bit RTZ accumulator "
                            "window (max_S=35; -14.6% fJ/FLOP, +5.30% TDP TFLOPS vs NVFP4 K=64) that "
                            "shifts FP32 RTZ block-scale rounding boundaries and diverges on 19.92% "
                            "(204/1,024, max_ulp=16) of varying-scale MXFP4 vectors vs K=64 and SM120 "
                            "OMMA.SF; pin k_size=0 (K=64) for deterministic cross-arch RLVR."
                        ),
                    )
                )

        # Law 11: A-Collector (.A_KEEP / .A_REUSE) commit-flush detection.
        if base in TCGEN05_MMA_OPS:
            has_keep = ".A_KEEP" in full_upper
            has_reuse = ".A_REUSE" in full_upper
            if has_keep:
                acollector_keep += 1
            if has_reuse:
                acollector_reuse += 1
            if has_reuse and commit_after_keep_idx is not None:
                acollector_commit_flush += 1
                commit_insn = insns[commit_after_keep_idx]
                findings.append(
                    AuditFinding(
                        law_id="ACOLLECTOR_COMMIT_FLUSH",
                        severity="error",
                        entry=entry_name,
                        insn_index=commit_after_keep_idx,
                        location=_format_loc(commit_insn),
                        opcode=f"{commit_insn['op']} -> {op}",
                        message=(
                            "tcgen05.commit (UTCBAR/UTCCOMMIT) issued between .A_KEEP and .A_REUSE "
                            "immediately flushes B300's 1-slot A-Collector back to SMEM; defer commit "
                            "until after the final .A_REUSE (.lastuse) MMA."
                        ),
                    )
                )
            if has_keep:
                a_keep_active = True
                commit_after_keep_idx = None
            elif has_reuse:
                # `.A_REUSE` without `.A_KEEP` is `.lastuse`, releasing the collector cleanly.
                a_keep_active = False
                commit_after_keep_idx = None
        elif base in ("UTCBAR", "UTCCOMMIT") or op_upper.startswith("TCGEN05.COMMIT"):
            if a_keep_active and commit_after_keep_idx is None:
                commit_after_keep_idx = i

        if base in SCALAR_FP32_OPS:
            scalar_fp32_all += 1
            if il:
                scalar_fp32_loop += 1
        elif base in PACKED_FP32_OPS:
            packed_fp32_all += 1
            if il:
                packed_fp32_loop += 1
                n_vec, has_reuse = _analyze_packed_fp32_vec_sources(insn["rest"])
                if n_vec >= 3:
                    # On sm_103a, Y (hardware yield=0, bit45==0) nullifies .reuse 100%;
                    # effective .reuse requires NO-YIELD (yield=1, bit45==1).
                    effective_reuse = has_reuse and not (insn["has_ctrl"] and insn["y"])
                    if effective_reuse:
                        ffma2_3vec_with_reuse_loop += 1
                    else:
                        ffma2_3vec_no_reuse_loop += 1
                        if first_ffma2_no_reuse_idx is None:
                            first_ffma2_no_reuse_idx = i

        # Track innermost-loop UTCCP, A-Collector coverage, and 2CTA MMA vs LDS.128 contention
        inner = innermost_loop[i]
        if inner is not None:
            if base == "UTCCP":
                loop_utccp_indices[inner].append(i)
            elif base in TCGEN05_MMA_OPS:
                tcgen05_mma_loop += 1
                loop_mma_counts[inner] += 1
                if inner not in loop_mma_first_idx:
                    loop_mma_first_idx[inner] = i
                if ".A_KEEP" in full_upper or ".A_REUSE" in full_upper:
                    loop_acollector_ops[inner] += 1
                if "2CTA" in op_upper or "CTA_GROUP_2" in op_upper or "2CTA" in rest_upper:
                    two_cta_mma_loop += 1
                    loop_2cta_mma_counts[inner] += 1
            elif base == "LDS":
                if set(op_parts[1:]) & {"128", "U128", "B128"}:
                    loop_lds128_indices[inner].append(i)

        # Track streaming global loads inside hot loops (LDG.E.128 vs LDG.E.256 / UTMALDG)
        if il:
            if base == "LDG":
                mods = set(op_parts[1:])
                if mods & {"256", "U256", "B256"}:
                    ldg_256_loop += 1
                elif mods & {"128", "U128", "B128"}:
                    ldg_128_loop += 1
                    if first_ldg128_loop_idx is None:
                        first_ldg128_loop_idx = i
            elif base in TMA_LOAD_OPS:
                utmaldg_loop += 1

        # Law 1 & 2: LDTM / STTM 16x256b cliff & split 16x32b
        if base == "LDTM":
            _sig, shape, _vec, has_stat = classify_ldtm_sttm(op)
            if has_stat:
                ldtm_max_stat += 1
            if shape == "16x256b":
                ldtm_16x256b += 1
                findings.append(
                    AuditFinding(
                        law_id="LDTM_16X256B_CLIFF",
                        severity="error",
                        entry=entry_name,
                        insn_index=i,
                        location=_format_loc(insn),
                        opcode=op,
                        message=(
                            "LDTM.16dp256bit hits B300's 2.78x TMEM readback cliff at equal 16 KB/it "
                            "(218.6 vs 607.9 B/cy/SM for LDTM.32x32b.x32); use LDTM.32x32b.x16/x32/x64."
                        ),
                    )
                )
            elif shape.startswith("16x32b"):
                ldtm_16x32b_split += 1
                findings.append(
                    AuditFinding(
                        law_id="LDTM_16X256B_CLIFF",
                        severity="warn",
                        entry=entry_name,
                        insn_index=i,
                        location=_format_loc(insn),
                        opcode=op,
                        message=(
                            "Split half-warp LDTM.16dp32bit doubles TMEM load issue overhead; "
                            "prefer full-warp LDTM.32x32b."
                        ),
                    )
                )
            elif shape == "32x32b":
                ldtm_32x32b += 1
        elif base == "STTM":
            _sig, shape, _vec, _has_stat = classify_ldtm_sttm(op)
            if shape == "16x256b":
                sttm_16x256b += 1
                findings.append(
                    AuditFinding(
                        law_id="STTM_16X256B_CLIFF",
                        severity="error",
                        entry=entry_name,
                        insn_index=i,
                        location=_format_loc(insn),
                        opcode=op,
                        message=(
                            "STTM.16dp256bit/16x256b hits B300's 3.24x TMEM write cliff at equal 16 KB/it "
                            "(247.4 vs 800.4 B/cy/SM for STTM.32x32b.x32, dual-port +1.7% with MMA); "
                            "use STTM.32x32b.x16/x32."
                        ),
                    )
                )
            elif shape == "32x32b":
                sttm_32x32b += 1

        # Law 5 & Law 6 (RD11 update): MUFU.EX2.BF16x2 advisory/trap, 14 non-EX2 packed Trap 715, & B2B EX2 stalls
        if base == "MUFU":
            mufu_mods = set(op_upper.split(".")[1:])
            if bool(mufu_mods & {"F16X2", "BF16X2"}) and bool(mufu_mods & B300_MUFU_NON_EX2_OPS):
                mufu_packed_non_ex2_traps += 1
                findings.append(
                    AuditFinding(
                        law_id="MUFU_PACKED_NON_EX2_TRAP715",
                        severity="error",
                        entry=entry_name,
                        insn_index=i,
                        location=_format_loc(insn),
                        opcode=op,
                        message=(
                            f"{op} traps CUDA_ERROR_ILLEGAL_INSTRUCTION (rc=715) on live B300 (sm_103a); "
                            "only packed MUFU.EX2.{F16x2,BF16x2} are live — all 14 non-EX2 packed MUFU ops trap."
                        ),
                    )
                )
        if op.startswith("MUFU.EX2"):
            ex2_indices.append(i)
            if "BF16" in op or "F16" in op:
                mufu_ex2_bf16_f16 += 1
                findings.append(
                    AuditFinding(
                        law_id="MUFU_EX2_BF16X2_TRAP",
                        severity="warn",
                        entry=entry_name,
                        insn_index=i,
                        location=_format_loc(insn),
                        opcode=op,
                        message=(
                            "MUFU.EX2.BF16x2/F16x2 runs at 8.00c/wop (1.00x element rate vs 4.00c scalar EX2) "
                            "with +30% latency (18 vs 14 cy) and 10,870x larger error vs FP32 (-9.86% E2E FA4 "
                            "when interleaved with FFMA2); note RD11 proved -40.5%..-55.5% pJ_dyn and +11.12% "
                            "throughput in serial BF16-tolerant FA loops on B300 (regresses -3.81% on SM120)."
                        ),
                    )
                )
            else:
                mufu_ex2_f32 += 1
            if (
                insn["has_ctrl"]
                and int(insn["stall"]) >= b2b_ex2_stall_threshold
                and i + 1 < n
                and bb_id[i + 1] == bb_id[i]
                and insns[i + 1]["op"].startswith("MUFU.EX2")
            ):
                mufu_ex2_b2b_s6 += 1
                findings.append(
                    AuditFinding(
                        law_id="MUFU_EX2_B2B_STALL",
                        severity="warn",
                        entry=entry_name,
                        insn_index=i,
                        location=_format_loc(insn),
                        opcode=op,
                        message=(
                            f"Back-to-back MUFU.EX2 with S{insn['stall']:02d} >= S{b2b_ex2_stall_threshold:02d} "
                            "drains SFU unoverlapped; interleave 1x FFMA2 : 2x MUFU.EX2."
                        ),
                    )
                )

        # Law 3: FFMA2/FMUL2/FADD2 x {IMAD, HFMA2, HMUL2, HADD2} d=1 0%-overlap hazard
        if base in PACKED_FP32_OPS:
            for d in (-1, 1):
                j = i + d
                if j < 0 or j >= n or bb_id[j] != bb_id[i]:
                    continue
                jop = insns[j]["op"]
                jb = jop.split(".")[0]
                if jb in FFMA2_HAZARD_OPS:
                    is_mov = jop.startswith("IMAD.MOV")
                    if is_mov:
                        ffma2_haz_d1_mov += 1
                    else:
                        ffma2_haz_d1_arith += 1
                    findings.append(
                        AuditFinding(
                            law_id="FFMA2_IMAD_HFMA2_HAZARD",
                            severity="warn" if is_mov else "error",
                            entry=entry_name,
                            insn_index=i,
                            location=_format_loc(insn),
                            opcode=f"{op} <-> {jop}",
                            message=(
                                "d=1 adjacency between packed FP32 (FFMA2/FMUL2/FADD2) and "
                                f"{jop} has 0% overlap on B300 SMSP; separate address/HFMA2 ops "
                                "outside the FFMA2 window."
                            ),
                        )
                    )

        # Law 7a: SHFL.BFLY + FMNMX missing CREDUX.MAX.F32
        if base == "CREDUX" and "MAX" in op and "F32" in op:
            credux_max_f32 += 1
        elif op.startswith("SHFL.BFLY"):
            next_ops = [insns[j]["op"] for j in range(i + 1, min(n, i + 5)) if bb_id[j] == bb_id[i]]
            if any(o.startswith("FMNMX") for o in next_ops):
                shfl_bfly_fmnmx += 1

        # Law 22 & 29 (#024): 6-entry zero-write-snoop RFC abstract interpreter & B300 MOV->FFMA 5c flip
        dst_gprs, src_gprs = _parse_gpr_dst_and_srcs(op_upper, rest)
        if base in FP32_CONSUMER_OPS and insn["has_ctrl"]:
            for _slot, sreg, _has_ru in src_gprs:
                if sreg in mov_def_gaps:
                    mov_idx, gap_cyc = mov_def_gaps[sreg]
                    if gap_cyc < 5:
                        mov_pipe_flip_hazards += 1
                        findings.append(
                            AuditFinding(
                                law_id="MOV_PIPE_FLIP_B300",
                                severity="error",
                                entry=entry_name,
                                insn_index=i,
                                location=_format_loc(insn),
                                opcode=f"{insns[mov_idx]['op']} -> {op}",
                                message=(
                                    f"B300 MOV -> {base} RAW gap on {sreg} is {gap_cyc}c (< 5c floor); "
                                    "B300 (sm_103a) executes MOV on the INT32/ALU pipe (MOV->FFMA = 5c, "
                                    "MOV->IADD3 = 4c — exact mirror of SM120 4c/5c)."
                                ),
                            )
                        )
        # Step 1 (RFC): check source reads against current 6-entry (3 ports x 2 banks) RFC
        for slot, sreg, has_ru in src_gprs:
            bank = int(sreg[1:]) % 2
            key = (slot, bank)
            if key in rfc_state:
                ent = rfc_state[key]
                if ent["reg"] == sreg:
                    if ent["dirty"] and (not insn["has_ctrl"] or ent["cycles_since_ow"] >= 6):
                        rfc_zero_write_snoop_hazards += 1
                        ow_insn = insns[ent["ow_idx"]]
                        findings.append(
                            AuditFinding(
                                law_id="RFC_ZERO_WRITE_SNOOP_HAZARD",
                                severity="error",
                                entry=entry_name,
                                insn_index=i,
                                location=_format_loc(insn),
                                opcode=f"{ow_insn['op']} -> {op}",
                                message=(
                                    f"Zero-write-snoop RFC hazard on {sreg} (port p{slot}, bank {bank}): "
                                    f"cached via .reuse at {_format_loc(insns[ent['cached_at']])}, "
                                    f"overwritten by {ow_insn['op']} at {_format_loc(ow_insn)} without "
                                    f"read-eviction or hi[45]=0 (Y) flush (gap {ent['cycles_since_ow']}c >= 6c); "
                                    "Blackwell RFC has zero write-snooping across ALL pipes and returns "
                                    "silent stale data."
                                ),
                            )
                        )
                    if not has_ru:
                        del rfc_state[key]
                else:
                    # Different register on same (port, bank) read-evicts the RFC slot cleanly.
                    del rfc_state[key]
        # Step 2 (RFC): populate .reuse slots when hi[45]==1 (not Y)
        if not (insn["has_ctrl"] and insn["y"]):
            for slot, sreg, has_ru in src_gprs:
                if has_ru:
                    bank = int(sreg[1:]) % 2
                    rfc_state[(slot, bank)] = {
                        "reg": sreg,
                        "cached_at": i,
                        "dirty": False,
                        "ow_idx": -1,
                        "cycles_since_ow": 0,
                    }
        # Step 3 (RFC): mark any cached register overwritten by this instruction as dirty (0 write-snoop)
        if dst_gprs:
            for ent in rfc_state.values():
                if ent["reg"] in dst_gprs:
                    ent["dirty"] = True
                    ent["ow_idx"] = i
                    ent["cycles_since_ow"] = 0
        # Step 4 (RFC): hi[45]==0 (Y) unconditionally flushes all 6 RFC entries even at W=1
        if insn["has_ctrl"] and insn["y"]:
            rfc_state.clear()
        # Step 5 (RFC): advance elapsed stall cycles since overwrite on all dirty entries
        step_stall = int(insn["stall"]) if insn["has_ctrl"] else 1
        for ent in rfc_state.values():
            if ent["dirty"]:
                ent["cycles_since_ow"] += step_stall

        # Update MOV RAW gap tracker for Law 29
        for r in dst_gprs:
            mov_def_gaps.pop(r, None)
        if base == "MOV" and insn["has_ctrl"]:
            for r in dst_gprs:
                mov_def_gaps[r] = (i, 0)
        if insn["has_ctrl"] and mov_def_gaps:
            expired: list[str] = []
            for r, (midx, gcyc) in list(mov_def_gaps.items()):
                ng = gcyc + int(insn["stall"])
                if ng >= 5:
                    expired.append(r)
                else:
                    mov_def_gaps[r] = (midx, ng)
            for r in expired:
                mov_def_gaps.pop(r, None)

        # Law 23 (#025): STS/STSM -> async proxy (UTMASTG/UTMAREDG/tcgen05.mma) missing FENCE.VIEW.ASYNC.S
        if base in ("STS", "STSM"):
            sts_unviewed_idx = i
            sts_saw_membar_only = False
        elif op_upper.startswith("FENCE.VIEW.ASYNC.S"):
            sts_unviewed_idx = None
            sts_saw_membar_only = False
        elif base in ("MEMBAR", "BAR") and sts_unviewed_idx is not None:
            sts_saw_membar_only = True
        elif base in ASYNC_PROXY_SMEM_CONSUMERS and sts_unviewed_idx is not None:
            sts_to_async_missing_fence_view += 1
            sts_insn = insns[sts_unviewed_idx]
            mb_note = (
                " (intervening MEMBAR/BAR does NOT drain generic SMEM MIO -> async proxy!)"
                if sts_saw_membar_only
                else ""
            )
            findings.append(
                AuditFinding(
                    law_id="STS_TO_ASYNC_MISSING_FENCE_VIEW",
                    severity="error",
                    entry=entry_name,
                    insn_index=i,
                    location=_format_loc(insn),
                    opcode=f"{sts_insn['op']} -> {op}",
                    message=(
                        f"Generic SMEM store {sts_insn['op']} at {_format_loc(sts_insn)} feeds async "
                        f"consumer {op} without FENCE.VIEW.ASYNC.S{mb_note}; MEMBAR.{{ALL,SC}}.CTA "
                        "corrupts 3.8-26.1% on UTMASTG and 7.3-8.6% on UTCHMMA — emit "
                        "fence.proxy.async.shared::cta (FENCE.VIEW.ASYNC.S) with ::: \"memory\"."
                    ),
                )
            )
            sts_unviewed_idx = None
            sts_saw_membar_only = False

        # Law 24 (#025): ptxas 13.3 hoisting SYNCS.ARRIVE / BAR.ARV above trailing STTM stores
        if base == "STTM":
            if hoist_arrive_idx is not None and (i - hoist_arrive_idx) <= 8:
                sttm_hoisted_syncs_arrive += 1
                arr_insn = insns[hoist_arrive_idx]
                findings.append(
                    AuditFinding(
                        law_id="STTM_HOISTED_SYNCS_ARRIVE",
                        severity="error",
                        entry=entry_name,
                        insn_index=hoist_arrive_idx,
                        location=_format_loc(arr_insn),
                        opcode=f"{arr_insn['op']} -> {op}",
                        message=(
                            f"{arr_insn['op']} at {_format_loc(arr_insn)} is scheduled ABOVE trailing "
                            f"{op} at {_format_loc(insn)}; ptxas 13.3 hoists barrier arrival above "
                            "STTM when tcgen05.fence::before_thread_sync (NOP barrier) is omitted."
                        ),
                    )
                )
                hoist_arrive_idx = None
            saw_sttm_in_bb = True
        elif op_upper.startswith(("SYNCS.ARRIVE", "BAR.ARV")):
            if saw_sttm_in_bb:
                hoist_arrive_idx = i
        elif (
            op_upper.startswith(("SYNCS.PHASECHK", "SYNCS.WAIT", "BAR.SYNC"))
            or base in ("LDTM",)
            or base in TCGEN05_MMA_OPS
        ):
            hoist_arrive_idx = None

        # Law 25 (#025): fence.proxy.alias landmine (MEMBAR.SC.SYS + CCTL.IVALL without ERRBAR)
        if op_upper.startswith("MEMBAR.SC.SYS"):
            membar_sc_sys_idx = i
            saw_errbar_since_sc_sys = False
        elif base in ("ERRBAR", "CGAERRBAR"):
            if membar_sc_sys_idx is not None:
                saw_errbar_since_sc_sys = True
        elif op_upper.startswith("CCTL.IVALL"):
            if (
                membar_sc_sys_idx is not None
                and not saw_errbar_since_sc_sys
                and (i - membar_sc_sys_idx) <= 4
            ):
                fence_proxy_alias_ops += 1
                findings.append(
                    AuditFinding(
                        law_id="FENCE_PROXY_ALIAS_SYS_LANDMINE",
                        severity="warn",
                        entry=entry_name,
                        insn_index=membar_sc_sys_idx,
                        location=_format_loc(insns[membar_sc_sys_idx]),
                        opcode=f"{insns[membar_sc_sys_idx]['op']} + {op}",
                        message=(
                            "MEMBAR.SC.SYS + CCTL.IVALL (without ERRBAR) matches the fence.proxy.alias "
                            "landmine (1,643c B300 / 800c SM120 + full 64 KB L1D wipe, 3.75-3.81x refill); "
                            "replace with explicit fence.proxy.async.shared::cta or scoped MEMBAR."
                        ),
                    )
                )
            membar_sc_sys_idx = None
            saw_errbar_since_sc_sys = False

        # Law 26 (#025): CCTL.IVALL inside loops (ld.acquire.gpu spin-poll) & ATOMG dead-dst RZ
        if op_upper.startswith("CCTL.IVALL") and il:
            cctl_ivall_in_loop += 1
            if first_cctl_ivall_loop_idx is None:
                first_cctl_ivall_loop_idx = i
        elif base == "ATOMG":
            atom_ops = [p.strip() for p in rest.split(",") if p.strip()]
            # ATOMG.E.ADD.* [PT,] RZ, ... -> dead destination register (should be fire-and-forget REDG)
            first_dst_idx = 1 if (atom_ops and _PRED_TOK_RE.match(atom_ops[0])) else 0
            if first_dst_idx < len(atom_ops) and atom_ops[first_dst_idx].upper() == "RZ":
                atomg_dead_dst_ops += 1
                if first_atomg_dead_dst_idx is None:
                    first_atomg_dead_dst_idx = i

        # Law 27 (#024): IMAD.WIDE same-parity (EE/OO) or src0/1==src2 non-dedup RF bank conflicts
        imad_wide_desc = _analyze_imad_wide_conflict(
            op_upper, rest, y_flag=bool(insn["y"]), has_ctrl=bool(insn["has_ctrl"])
        )
        if imad_wide_desc is not None:
            imad_wide_same_parity_ops += 1
            if first_imad_wide_conflict_idx is None:
                first_imad_wide_conflict_idx = i
                first_imad_wide_conflict_desc = imad_wide_desc

        # Law 28 (RD10 update): B300 128-bit aligned quad URF law T_B300 = max(2, #q)
        # (<= 2 quads hits 0.466 wops/cy; >= 3 quads drops to 0.320, +45.6% 2Q win; SM120 is max(1, #q)).
        urf_quads = _analyze_urf_quad_sources(op_upper, rest)
        if len(urf_quads) >= 3:
            urf_128b_quad_conflicts += 1
            if len(urf_quads) > max_urf_quads_seen:
                max_urf_quads_seen = len(urf_quads)
            if first_urf_quad_idx is None:
                first_urf_quad_idx = i

        # Law 30 (RD9): Universal B300 [Y=1, S12..S15] silent stall-collapse ban
        if insn["has_ctrl"] and insn.get("cubit_y", False) and int(insn["stall"]) >= 12:
            y1_stall_ge12_hazards += 1
            findings.append(
                AuditFinding(
                    law_id="RD9_B300_Y1_STALL_GE12",
                    severity="error",
                    entry=entry_name,
                    insn_index=i,
                    location=_format_loc(insn),
                    opcode=op,
                    message=(
                        f"B300 sm_103a instruction carries Y=1 with S{int(insn['stall']):02d} (>= S12); "
                        "[Y=1, S12..S13] execute as <= 1c and [Y=1, S14..S15] collapse to 2..7c at W=32 "
                        "(444/444 silent corruption) — require strict Y=0 (-:S12..S15)."
                    ),
                )
            )

        # Law 31 (RD9): 5-tier stratified tcgen05 UR/UP latency floor (operands AND @UPx pred guard)
        if base in TCGEN05_LAT_CONSUMERS and insn["has_ctrl"]:
            for reg_key, tier in _tcgen05_ur_up_requirements(insn["pred"], rest):
                need_pred = tier in ("guard", "acc")
                for k in range(i - 1, -1, -1):
                    if bb_id[k] != bb_id[i]:
                        break
                    p_ins = insns[k]
                    p_op_upper = p_ins["op"].upper()
                    p_base = p_op_upper.split(".")[0]
                    if p_base in ("BAR", "BSYNC"):
                        break
                    p_urs, p_ups = _parse_uniform_defs(p_op_upper, p_ins["rest"])
                    hit_def = (reg_key in p_ups) if need_pred else (reg_key in p_urs)
                    if not hit_def:
                        continue
                    dist = sum(max(1, int(insns[m]["stall"])) for m in range(k, i))
                    has_y1_ge12 = any(
                        insns[m]["has_ctrl"] and insns[m].get("cubit_y", False) and int(insns[m]["stall"]) >= 12
                        for m in range(k, i)
                    )
                    p_cubit_y = bool(p_ins["has_ctrl"] and p_ins.get("cubit_y", False))
                    req_floor: int | None = None
                    violated = False
                    if p_base == "UMOV" and tier == "tmem":
                        req_floor = 1
                        violated = dist < 1
                    elif p_base == "UMOV" and tier == "gdesc":
                        req_floor = 2
                        # Hardware [Y=0, S01] executes as 2c (PASS), whereas [Y=1, S01] fails 444/444!
                        violated = (dist < 1) or (dist == 1 and p_cubit_y) or has_y1_ge12
                    elif p_base in UDP_ALU_PRODUCERS and tier in ("gdesc", "tmem"):
                        req_floor = 8
                        violated = (dist < 8) or has_y1_ge12
                    elif p_base in UPRED_PRODUCERS and tier == "acc":
                        req_floor = 9
                        violated = (dist < 9) or has_y1_ge12
                    elif p_base in UPRED_PRODUCERS and tier == "guard":
                        req_floor = 10
                        violated = (dist < 10) or has_y1_ge12
                    if violated and req_floor is not None:
                        tcgen05_ur_up_latency_hazards += 1
                        y_note = " (with Y=1 stall collapse!)" if (has_y1_ge12 or (p_base == "UMOV" and dist == 1 and p_cubit_y)) else ""
                        findings.append(
                            AuditFinding(
                                law_id="RD9_B300_TCGEN05_UR_UP_LATENCY",
                                severity="error",
                                entry=entry_name,
                                insn_index=i,
                                location=_format_loc(insn),
                                opcode=f"{p_ins['op']} -> {op}",
                                message=(
                                    f"B300 tcgen05 {p_base} -> {op} ({tier} {reg_key}) gap is {dist}c{y_note} "
                                    f"(< {req_floor}c silicon floor; 5-tier floors: UMOV->tmem 1c, UMOV->gdesc 2c, "
                                    "UIADD3/ULOP3/ULEA->gdesc 8c, UISETP->acc 9c, UISETP->@UPx guard 10c; "
                                    "strict Y=0 at >=12c)."
                                ),
                            )
                        )
                    break

        # Law 32 (RD9 / COM-017): Redundant __threadfence() (MEMBAR.{SC,ALL}.GPU / CCTL.IVALL) before PREEXIT
        if base in GLOBAL_STORE_OR_ATOMIC_OPS:
            last_gpu_fence_idx = None
        elif op_upper.startswith(("MEMBAR.SC.GPU", "MEMBAR.ALL.GPU", "CCTL.IVALL")):
            last_gpu_fence_idx = i
        elif base == "PREEXIT":
            if last_gpu_fence_idx is not None and (i - last_gpu_fence_idx) <= 8:
                pdl_redundant_fence_preexit += 1
                f_ins = insns[last_gpu_fence_idx]
                findings.append(
                    AuditFinding(
                        law_id="PDL_REDUNDANT_FENCE_BEFORE_PREEXIT",
                        severity="warn",
                        entry=entry_name,
                        insn_index=last_gpu_fence_idx,
                        location=_format_loc(f_ins),
                        opcode=f"{f_ins['op']} -> {op}",
                        message=(
                            f"Redundant {f_ins['op']} issued {i - last_gpu_fence_idx} insn(s) before PREEXIT "
                            "with no intervening global store/atomic; PTX ACQBULK already guarantees primary "
                            "CTA completion and global write visibility (+397 ns/k SM120 / +502 ns/k B300; "
                            "remove __threadfence() before griddepcontrol.launch_dependents)."
                        ),
                    )
                )
            last_gpu_fence_idx = None

        # Law 33 (RD9 / COM-018): 4-insn non-FTZ ex2.approx.f32 wrapper (FSETP.GEU -126 + @!P FMUL + MUFU.EX2)
        if (
            base == "FSETP"
            and bool(set(op_parts[1:]) & {"GEU", "GE"})
            and "FTZ" not in op_parts[1:]
            and _FSETP_NEG126_RE.search(rest)
        ):
            dst_p = rest.split(",")[0].strip().upper()
            if re.fullmatch(r"P\d+", dst_p):
                saw_ex2 = False
                saw_pred_fmul = False
                for j in range(i + 1, min(n, i + 9)):
                    if bb_id[j] != bb_id[i]:
                        break
                    jop_u = insns[j]["op"].upper()
                    jpred_u = insns[j]["pred"].upper()
                    if jop_u.startswith("MUFU.EX2"):
                        saw_ex2 = True
                    elif jpred_u == f"@!{dst_p}" and jop_u.startswith("FMUL"):
                        saw_pred_fmul = True
                if saw_ex2 and saw_pred_fmul:
                    nonftz_ex2_wrappers += 1
                    findings.append(
                        AuditFinding(
                            law_id="NONFTZ_EX2_WRAPPER_TRAP",
                            severity="warn",
                            entry=entry_name,
                            insn_index=i,
                            location=_format_loc(insn),
                            opcode=f"{op} + MUFU.EX2",
                            message=(
                                "Detected 4-insn non-FTZ ex2.approx.f32 wrapper (FSETP.GEU -126 -> @!P FMUL -> "
                                "MUFU.EX2 -> @!P FMUL); raw MUFU.EX2 early-out triggers at |x| >= 128.0f "
                                "(biased_exp >= 0x86), opening the (-256.0, -126.0) trap and costing "
                                "-4.72%..-5.33% TF / +4.96%..+5.80% J on B300 (-1.38% TF SM120) — use "
                                "ex2.approx.ftz.f32 or -ftz=true / --use_fast_math unless subnormal 2^-127 is required."
                            ),
                        )
                    )

        # Law 35 (RD10 P0): CCTL.E.RML2 (discard.global.L2) dirty-write silent-obliteration guard
        op_mods_u = set(op_upper.split(".")[1:])
        if base == "CCTL" and "RML2" in op_mods_u:
            cctl_rml2_ops += 1
            findings.append(
                AuditFinding(
                    law_id="CCTL_RML2_DIRTY_DISCARD",
                    severity="error",
                    entry=entry_name,
                    insn_index=i,
                    location=_format_loc(insn),
                    opcode=op,
                    message=(
                        "CCTL.E.RML2 (discard.global.L2) silently discards dirty L2 lines without DRAM "
                        "writeback (100.0% silent data loss across ALL 11 dirty modes on B300 & SM120: "
                        "st.wt, st.release.sys+membar.sys, atomicAdd, partial writes, and prior kernels); "
                        "use ONLY on provably dead, 128B-aligned scratch lines."
                    ),
                )
            )

        # Law 36 (RD10 P0): UMEMSETS URZ-only fill operand (Trap 715) & mandatory FENCE.VIEW.ASYNC.S
        if op_upper.startswith("FENCE.VIEW.ASYNC.S"):
            umemsets_unviewed_idx = None
        if base == "UMEMSETS":
            um_ops = [p.strip() for p in rest.split(",") if p.strip()]
            if len(um_ops) >= 2 and um_ops[1].upper().lstrip("-~|").rstrip("|") != "URZ":
                umemsets_non_urz_ops += 1
                findings.append(
                    AuditFinding(
                        law_id="UMEMSETS_NON_URZ_TRAP715",
                        severity="error",
                        entry=entry_name,
                        insn_index=i,
                        location=_format_loc(insn),
                        opcode=op,
                        message=(
                            f"UMEMSETS fill operand `{um_ops[1]}` != URZ triggers unconditional decode-time "
                            "CUDA_ERROR_ILLEGAL_INSTRUCTION (rc=715) on B300 & SM120 even when register == 0."
                        ),
                    )
                )
            umemsets_unviewed_idx = i
        elif umemsets_unviewed_idx is not None and base in UMEMSETS_SMEM_CONSUMERS:
            umemsets_missing_fence_view += 1
            u_ins = insns[umemsets_unviewed_idx]
            findings.append(
                AuditFinding(
                    law_id="UMEMSETS_MISSING_FENCE_VIEW",
                    severity="error",
                    entry=entry_name,
                    insn_index=i,
                    location=_format_loc(insn),
                    opcode=f"{u_ins['op']} -> {op}",
                    message=(
                        f"{op} consumes SMEM after {u_ins['op']} at {_format_loc(u_ins)} without "
                        "intervening FENCE.VIEW.ASYNC.S (100/100 deterministic torn reads across full "
                        "1,024c sweep on B300; __syncthreads()/BAR.SYNC alone does not drain UMEMSETS)."
                    ),
                )
            )
            umemsets_unviewed_idx = None

        # Law 37 (RD10 P0): UTCCP -> LDTM RAW hazard without intervening UTCBAR (tcgen05.commit)
        if base == "UTCCP":
            utccp_uncommitted_idx = i
        elif base in ("UTCBAR", "UTCCOMMIT") or op_upper.startswith("TCGEN05.COMMIT"):
            utccp_uncommitted_idx = None
        elif base == "LDTM" and utccp_uncommitted_idx is not None:
            utccp_ldtm_raw_hazards += 1
            cp_ins = insns[utccp_uncommitted_idx]
            findings.append(
                AuditFinding(
                    law_id="UTCCP_LDTM_RAW",
                    severity="error",
                    entry=entry_name,
                    insn_index=i,
                    location=_format_loc(insn),
                    opcode=f"{cp_ins['op']} -> {op}",
                    message=(
                        f"{op} reads TMEM after {cp_ins['op']} at {_format_loc(cp_ins)} without "
                        "intervening UTCBAR (tcgen05.commit + mbarrier wait); BAR.SYNC alone suffers "
                        "200/200 silent RAW corruption on B300."
                    ),
                )
            )
            utccp_uncommitted_idx = None

        # Law 38 (RD10 P0): cta_group::2 sB WAR Heisenbug & multi-warp UTCATOMSWS.2CTA Trap 719
        is_2cta_mma = base in TCGEN05_MMA_OPS and (
            "2CTA" in op_upper or "CTA_GROUP_2" in op_upper or "2CTA" in rest_upper
        )
        if is_2cta_mma:
            two_cta_mma_uncommitted_idx = i
        elif base in ("UTCBAR", "UTCCOMMIT") or op_upper.startswith("TCGEN05.COMMIT"):
            two_cta_mma_uncommitted_idx = None
        elif two_cta_mma_uncommitted_idx is not None and (
            base in ("STS", "STSM", "UTMALDG", "UMEMSETS")
            or (base == "UBLKCP" and ".S.G" in op_upper)
        ):
            two_cta_sb_war_hazards += 1
            m_ins = insns[two_cta_mma_uncommitted_idx]
            findings.append(
                AuditFinding(
                    law_id="TWO_CTA_SB_WAR",
                    severity="error",
                    entry=entry_name,
                    insn_index=i,
                    location=_format_loc(insn),
                    opcode=f"{m_ins['op']} -> {op}",
                    message=(
                        f"SMEM write {op} after cta_group::2 MMA ({m_ins['op']} at {_format_loc(m_ins)}) "
                        "without intervening multicast UTCBAR (tcgen05.commit.cta_group::2.multicast::cluster "
                        "+ SYNCS wait); causes 200/200 silent Follower sB zeroing bare-metal (0/200 under memcheck!)."
                    ),
                )
            )
            two_cta_mma_uncommitted_idx = None

        if base == "UTCATOMSWS" and ("2CTA" in op_upper or "2CTA" in rest_upper):
            if not insn["pred"].strip():
                two_cta_multiwarp_allocs += 1
                findings.append(
                    AuditFinding(
                        law_id="TWO_CTA_MULTIWARP_ALLOC",
                        severity="error",
                        entry=entry_name,
                        insn_index=i,
                        location=_format_loc(insn),
                        opcode=op,
                        message=(
                            f"Un-predicated {op} risks multi-warp cta_group::2 TMEM allocation, which throws "
                            "CUDA_ERROR_LAUNCH_FAILED (Trap 719) on B300; guard with single-warp election (@UPx)."
                        ),
                    )
                )

        # Law 39 (RD11 P0): B300 BRA/BRA.U stall >= S04 wrong-path speculative fetch floor
        if base == "BRA" and insn["has_ctrl"] and int(insn["stall"]) < 4:
            b300_bra_stall_lt4 += 1
            findings.append(
                AuditFinding(
                    law_id="B300_BRA_STALL_LT4",
                    severity="error",
                    entry=entry_name,
                    insn_index=i,
                    location=_format_loc(insn),
                    opcode=op,
                    message=(
                        f"{op} carries S{int(insn['stall']):02d} (< S04) on B300; under-scheduled branches "
                        "trigger wrong-path speculative fetch (+3.00c diagonal 0x40/0x50/0x60 cliff, -16 B L0 I$, "
                        "and +141.3% branch pJ_dyn: 24.0 -> 57.9 pJ). Enforce >= S04 (S05); do NOT pad 0x40."
                    ),
                )
            )

        # Law 40 (RD11/RD14 LL-4 P0) & Law 55: Unified 54-op SB0..SB5 cap across LDG + TLD/TLD4/TEX/SULD
        # plus FIRST_N 53 -> 54 cross-barrier saturation freeze when ANY subsequent load follows before draining!
        if insn["has_ctrl"]:
            for wb in insn.get("waits", ()):
                pending_sb[wb] = 0
                pending_sb_loads[wb] = 0
                sb_first_n_reported.discard(wb)
            if base == "DEPBAR":
                dm = _DEPBAR_SB_RE.search(rest)
                if dm:
                    sb_idx = int(dm.group(1))
                    sb_lim = int(dm.group(2), 0)
                    pending_sb[sb_idx] = min(pending_sb[sb_idx], sb_lim)
                    pending_sb_loads[sb_idx] = min(pending_sb_loads[sb_idx], sb_lim)
                    if pending_sb_loads[sb_idx] < B300_SB_MAX_PENDING:
                        sb_first_n_reported.discard(sb_idx)
            set_sbs = {b for b in (insn.get("rbar"), insn.get("wbar")) if b is not None}
            is_unified_load = base in SB_UNIFIED_LOAD_OPS
            # First check Law 40 same-barrier overflow (> 54)
            overflowed_same_sb = False
            for sb_idx in sorted(set_sbs):
                pending_sb[sb_idx] += 1
                if is_unified_load:
                    pending_sb_loads[sb_idx] += 1
                if pending_sb[sb_idx] > B300_SB_MAX_PENDING:
                    overflowed_same_sb = True
                    sb_overflow_54_hazards += 1
                    findings.append(
                        AuditFinding(
                            law_id="SB_CAPACITY_OVERFLOW_54",
                            severity="error",
                            entry=entry_name,
                            insn_index=i,
                            location=_format_loc(insn),
                            opcode=op,
                            message=(
                                f"SB{sb_idx} has {pending_sb[sb_idx]} unwaited ops (> {B300_SB_MAX_PENDING} "
                                "unified LDG+TLD/TLD4/TEX/SULD Blackwell hardware FIFO cap); triggers "
                                "+813..+853c drain cliff on B300 (stripe across W4/W5 for 4.09x issue rescue)."
                            ),
                        )
                    )
            # Law 55 (RD14 P0 LL-4): FIRST_N 53 -> 54 cross-barrier saturation freeze
            if is_unified_load and not overflowed_same_sb:
                for sat_sb in range(6):
                    if (
                        sat_sb not in set_sbs
                        and pending_sb_loads[sat_sb] >= B300_SB_MAX_PENDING
                        and sat_sb not in sb_first_n_reported
                    ):
                        sb_first_n_reported.add(sat_sb)
                        sb_first_n_53_freezes += 1
                        tgt_desc = (
                            f"SB{sorted(set_sbs)[0]}" if set_sbs else "untagged load"
                        )
                        findings.append(
                            AuditFinding(
                                law_id="SB_FIRST_N_53_CROSS_BARRIER_FREEZE",
                                severity="error",
                                entry=entry_name,
                                insn_index=i,
                                location=_format_loc(insn),
                                opcode=op,
                                message=(
                                    f"RD14 P0 (LL-4): SB{sat_sb} already holds {pending_sb_loads[sat_sb]} "
                                    f"pending unified LDG/TLD/TLD4/TEX/SULD loads when {op} issues onto "
                                    f"{tgt_desc} without draining SB{sat_sb}; reaching 54 loads on SBx "
                                    "freezes the very next load even onto an EMPTY barrier (+429..+495c "
                                    "B300: LDG 254->683c, TLD 922->1417c, MIX 868->1360c). Cap non-stalling "
                                    "loads per SBx at 53 whenever any load follows before draining."
                                ),
                            )
                        )

        # Law 41 (RD12 P1): ATOMS.CAST.SPIN[.64] & ATOMS.POPC.INC.32 32x cliff detector
        if base == "ATOMS":
            if {"CAST", "SPIN"}.issubset(op_mods_u):
                atoms_cast_spin_ops += 1
                findings.append(
                    AuditFinding(
                        law_id="ATOMS_CAST_SPIN_SMEM",
                        severity="warn",
                        entry=entry_name,
                        insn_index=i,
                        location=_format_loc(insn),
                        opcode=op,
                        message=(
                            f"{op} lowers F32/U64 SMEM atomics to a 5-insn software CAS spin-loop "
                            "(96c SBDA / 3,145-3,433c SA / 1,709-2,239c CTA storm); use SHFL.BFLY + ELECT + "
                            "1-lane ATOMS for F32 (18.1x warp / 35.7-46.0x CTA, 16.9x pJ_dyn) or narrow U64 "
                            "CTA counters to uint32_t (ATOMS.POPC.INC.32 = 1.001c on B300)."
                        ),
                    )
                )
            elif "POPC" not in op_mods_u:
                a_ops = [p.strip() for p in rest.split(",") if p.strip()]
                dst_i = 1 if (a_ops and _PRED_TOK_RE.match(a_ops[0])) else 0
                dst_tok = a_ops[dst_i].upper() if dst_i < len(a_ops) else ""
                val_tok = a_ops[-1].upper() if len(a_ops) >= dst_i + 3 else ""
                is_live_inc1 = (
                    "ADD" in op_mods_u
                    and dst_tok != "RZ"
                    and val_tok in ("1", "0X1", "0X00000001")
                )
                is_non_max_inc = (
                    "INC" in op_mods_u
                    and val_tok not in ("0XFFFFFFFF", "4294967295", "-1")
                )
                if is_live_inc1 or is_non_max_inc:
                    atoms_popc_cliff_ops += 1
                    findings.append(
                        AuditFinding(
                            law_id="ATOMS_POPC_INC_CLIFF",
                            severity="warn",
                            entry=entry_name,
                            insn_index=i,
                            location=_format_loc(insn),
                            opcode=op,
                            message=(
                                f"{op} falls off B300's ATOMS.POPC.INC.32 fast path (1.001c -> 32.0c, "
                                "11.86x-33.18x pJ_dyn cliff); use discarded-return RZ + compile-time +1 "
                                "(red.shared.add.u32 [a], 1 or red.shared.inc.u32 [a], 0xffffffff) or "
                                "REDUX.SUM + ELECT for arbitrary U32 values (2.80x / 4.31x pJ_dyn)."
                            ),
                        )
                    )

        # Law 42 (RD12 P1): Collect static SMEM immediate offsets inside loops for B300 bit 17 / 128 KiB TMA split
        if inner is not None:
            sm_m = _SMEM_IMM_OFF_RE.search(rest)
            if sm_m:
                imm_off = int(sm_m.group(1), 16)
                if base == "UTMALDG" or (base == "UBLKCP" and ".S.G" in op_upper):
                    loop_tma_g2s_offs[inner].append((i, imm_off))
                elif base in ("UTMASTG", "UTMAREDG") or (base == "UBLKCP" and ".G.S" in op_upper):
                    loop_tma_s2g_offs[inner].append((i, imm_off))
                elif base in ("STS", "STSM"):
                    loop_warp_sts_offs[inner].append((i, imm_off))
                elif base in ("LDS", "LDSM"):
                    loop_warp_lds_offs[inner].append((i, imm_off))

        # Law 44 (RD13 P0): CS2R.64 symmetric lo=6 / hi=6 stall floor (both Rd & Rd+1 read STALE at S=1..5!)
        if base in ("BAR", "BSYNC"):
            cs2r64_defs.clear()
        else:
            if cs2r64_defs and insn["has_ctrl"]:
                all_srcs = _parse_all_gpr_srcs(op_upper, rest)
                for sr in sorted(all_srcs):
                    if sr in cs2r64_defs:
                        prod_idx, acc_st, half_tag = cs2r64_defs[sr]
                        if acc_st < 6:
                            cs2r64_stall_lt6_hazards += 1
                            p_ins = insns[prod_idx]
                            findings.append(
                                AuditFinding(
                                    law_id="CS2R64_STALL_LT6",
                                    severity="error",
                                    entry=entry_name,
                                    insn_index=i,
                                    location=_format_loc(insn),
                                    opcode=f"{p_ins['op']} -> {op}",
                                    message=(
                                        f"RD13 P0: {op} reads 64-bit CS2R {half_tag} half `{sr}` after "
                                        f"{acc_st}c (< 6c floor; from {p_ins['op']} at {_format_loc(p_ins)}). "
                                        "CS2R.64 is symmetric lo=6 / hi=6 on BOTH B300 & SM120 — both Rd and "
                                        "Rd+1 read STALE at S=1..5 across MOV/IADD3/LOP3; require S >= 6."
                                    ),
                                )
                            )
            dst_gprs_cur, _ = _parse_gpr_dst_and_srcs(op_upper, rest)
            for dg in dst_gprs_cur:
                cs2r64_defs.pop(dg, None)
                if base != "MOV":
                    reg_consts.pop(dg, None)
            if base == "CS2R" and "32" not in op_mods_u:
                ops_c = [p.strip() for p in rest.split(",") if p.strip()]
                if ops_c:
                    dm_c = _VEC_REG_SRC_RE.match(ops_c[0])
                    if dm_c and dm_c.group(1) != "RZ":
                        rn_c = int(dm_c.group(1)[1:])
                        cs2r64_defs[f"R{rn_c}"] = (i, 0, "lo")
                        cs2r64_defs[f"R{rn_c + 1}"] = (i, 0, "hi")
            if cs2r64_defs:
                step_st = max(1, int(insn["stall"])) if insn["has_ctrl"] else 1
                cs2r64_defs = {
                    rk: (p_i, a_s + step_st, ht)
                    for rk, (p_i, a_s, ht) in cs2r64_defs.items()
                    if (a_s + step_st) < 6
                }

        # Law 45 (RD13 P0): CS2UR (0x8cb) is SM120-only and absent from B300 sm_103a ISA (Trap 715)
        if base == "CS2UR":
            cs2ur_b300_traps += 1
            findings.append(
                AuditFinding(
                    law_id="B300_CS2UR_ABSENT_TRAP",
                    severity="error",
                    entry=entry_name,
                    insn_index=i,
                    location=_format_loc(insn),
                    opcode=op,
                    message=(
                        f"RD13 P0: {op} (0x8cb) is SM120-only and ABSENT from B300 (sm_103a) ISA "
                        "(traps CUDA 715); use CS2R.32/CS2R.64 (2.000 wops/cy/SM, zero 2-reg tax on B300)."
                    ),
                )
            )

        # Law 46 (RD13 P0) & Law 47 barrier-gate tracking: BAR 0 partial-count trap 715
        if base == "BAR":
            bar_id, has_cnt = _parse_bar_id_and_count(op_upper, rest)
            if bar_id == 0:
                if has_cnt:
                    bar0_partial_indices.append(i)
                else:
                    if bar0_full_idx is None:
                        bar0_full_idx = i
                    # Full-CTA BAR 0 (__syncthreads) does NOT gate consumer TRY_ALLOC behind producer DEALLOC!
                    saw_pc_gate_for_usetmaxnreg = False
                    saw_bar0_before_usetmaxnreg = True
            elif bar_id is not None and bar_id != 0:
                saw_pc_gate_for_usetmaxnreg = True
                saw_bar0_before_usetmaxnreg = False
            elif op_upper.startswith(("BAR.ARV", "BAR.ARRIVE")):
                b_ops = [p.strip() for p in rest.split(",") if p.strip()]
                b_id_arv = _parse_int_imm(b_ops[0]) if b_ops else None
                if b_id_arv is not None and b_id_arv != 0:
                    saw_pc_gate_for_usetmaxnreg = True
                    saw_bar0_before_usetmaxnreg = False
        elif base == "SYNCS":
            saw_pc_gate_for_usetmaxnreg = True
            saw_bar0_before_usetmaxnreg = False

        # Law 47 (RD13 P0): Ungated USETMAXREG.TRY_ALLOC spin-wait (+21-44 W) & 3-WG CTAPOOL = 504 cap
        if base == "USETMAXREG":
            umr_ops = [p.strip() for p in rest.split(",") if p.strip()]
            reg_cnt_imm: int | None = None
            has_up_dst = False
            for tok in umr_ops:
                if re.fullmatch(r"UP\d+", tok.upper()):
                    has_up_dst = True
                iv = _parse_int_imm(tok)
                if iv is not None:
                    reg_cnt_imm = iv
            if reg_cnt_imm is not None and reg_cnt_imm > 0:
                usetmaxnreg_role_counts.append((i, reg_cnt_imm))
            is_try_alloc = ("TRY_ALLOC" in op_upper) or (
                "ALLOC" in op_mods_u and "DEALLOC" not in op_mods_u
            )
            if is_try_alloc:
                # Detect spin-wait loop (`UPx` + `@!UPx BRA` / `BRA.U !UPx`) OR post-BAR.SYNC-0 ungated TRY_ALLOC
                has_spin_bra = False
                for j in range(i + 1, min(n, i + 5)):
                    j_op = insns[j]["op"].upper()
                    j_pred = insns[j]["pred"].upper()
                    j_rest = insns[j]["rest"].upper()
                    if j_op.startswith("BRA") and (
                        "!UP" in j_pred or "!UP" in j_rest or "@!UP" in j_pred
                    ):
                        has_spin_bra = True
                        break
                if (has_spin_bra or has_up_dst or saw_bar0_before_usetmaxnreg) and not saw_pc_gate_for_usetmaxnreg:
                    usetmaxnreg_ungated_spins += 1
                    findings.append(
                        AuditFinding(
                            law_id="USETMAXREG_UNGATED_SPIN",
                            severity="warn",
                            entry=entry_name,
                            insn_index=i,
                            location=_format_loc(insn),
                            opcode=op,
                            message=(
                                f"RD13 P0: Ungated {op} spin-wait reachable without a preceding non-0 "
                                "BAR/SYNCS producer-consumer gate; failed TRY_ALLOC spins every ~31-35c "
                                "leaking +21.1-29.6 W (+13.8 W active FFMA) on B300 and +32.5-44.1 W on "
                                "SM120 — gate consumer setmaxnreg.inc behind producer bar.arrive / bar.sync (ID 1..15)."
                            ),
                        )
                    )

        # Law 48 (RD13 P0): TMA 128 B SMEM alignment (rc=716) & 0x080 swizzle phase-shift (100% silent corruption)
        if base in TMA_SMEM_OPS:
            sm_m_all = _SMEM_IMM_OFF_RE.search(rest)
            imm_tma_off = int(sm_m_all.group(1), 16) if sm_m_all else None
            if imm_tma_off is not None:
                if (imm_tma_off % 128) != 0:
                    tma_smem_align_128b_traps += 1
                    findings.append(
                        AuditFinding(
                            law_id="TMA_SMEM_ALIGN_128B_TRAP716",
                            severity="error",
                            entry=entry_name,
                            insn_index=i,
                            location=_format_loc(insn),
                            opcode=op,
                            message=(
                                f"RD13 P0: {op} SMEM offset 0x{imm_tma_off:x} violates 128 B alignment — "
                                "traps CUDA_ERROR_MISALIGNED_ADDRESS (rc=716) even under SWZ_NONE across "
                                "UTMALDG.2D, GATHER4, UTMASTG.2D, and SCATTER4."
                            ),
                        )
                    )
                elif (imm_tma_off & 0x80) != 0:
                    tma_swizzle_0x080_warnings += 1
                    findings.append(
                        AuditFinding(
                            law_id="TMA_SWIZZLE_0X080_PHASE_TRAP",
                            severity="warn",
                            entry=entry_name,
                            insn_index=i,
                            location=_format_loc(insn),
                            opcode=op,
                            message=(
                                f"RD13 P0: {op} static SMEM offset 0x{imm_tma_off:x} carries 0x080 phase "
                                "offset — safe ONLY under SWZ_NONE; causes 100% silent data corruption "
                                "(zero rc=716 trap!) under any non-NONE swizzle. Align to full period: "
                                "256 B (SWZ_32B/ATOM_64B), 512 B (SWZ_64B/ATOM_32B/FLIP_8B), 1024 B (SWZ_128B)."
                            ),
                        )
                    )
            if base == "UTMALDG" and "W128" in op_mods_u:
                utmaldg_w128_offsets.append((i, imm_tma_off))

        # Law 49a (RD13 P0): 20-bit mbarrier.expect_tx overflow (>= 2^20 = 1,048,576 B -> rc=719)
        if base == "SYNCS" and ("TRANS64" in op_mods_u or "EXPECT_TX" in op_upper):
            tx_ops = [p.strip() for p in rest.split(",") if p.strip()]
            tx_bad_val: int | None = None
            for tok in tx_ops:
                if "[" in tok:
                    continue
                iv = _parse_int_imm(tok)
                if iv is not None and iv >= BLACKWELL_MBAR_EXPECT_TX_LIMIT:
                    tx_bad_val = iv
                    break
                tu = tok.upper()
                if tu in ureg_consts and ureg_consts[tu] >= BLACKWELL_MBAR_EXPECT_TX_LIMIT:
                    tx_bad_val = ureg_consts[tu]
                    break
                if tu in reg_consts and reg_consts[tu] >= BLACKWELL_MBAR_EXPECT_TX_LIMIT:
                    tx_bad_val = reg_consts[tu]
                    break
            if tx_bad_val is not None:
                mbar_expect_tx_20bit_traps += 1
                findings.append(
                    AuditFinding(
                        law_id="TMA_MBAR_EXPECT_TX_20BIT_TRAP719",
                        severity="error",
                        entry=entry_name,
                        insn_index=i,
                        location=_format_loc(insn),
                        opcode=op,
                        message=(
                            f"RD13 P0: {op} passes tx_bytes={tx_bad_val} (0x{tx_bad_val:x} >= 2^20 = "
                            "1,048,576 B); Blackwell's 20-bit mbarrier.expect_tx deterministically traps "
                            "CUDA_ERROR_LAUNCH_FAILED (rc=719) — cap single call <= 1,048,575 B & cumulative <= 2^20 B."
                        ),
                    )
                )

        # Law 49b (RD13 P0): UTMASTG negative coordinate (r<0 / x<0 -> rc=715, whereas r>=NROWS -> rc=0)
        if base == "UTMASTG":
            st_ops = [p.strip() for p in rest.split(",") if p.strip()]
            neg_coord_tok: str | None = None
            for tok in st_ops:
                if "[" in tok or tok.upper().startswith("DESC"):
                    continue
                if _NEG_COORD_TOKEN_RE.fullmatch(tok):
                    neg_coord_tok = tok
                    break
                tu = tok.upper()
                for cmap in (ureg_consts, reg_consts):
                    if tu in cmap:
                        v = cmap[tu]
                        if v < 0 or (0x80000000 <= v <= 0xFFFFFFFF):
                            neg_coord_tok = f"{tok}={v}"
                            break
                if neg_coord_tok is not None:
                    break
            if neg_coord_tok is not None:
                tma_neg_coord_store_traps += 1
                findings.append(
                    AuditFinding(
                        law_id="TMA_UTMASTG_NEG_COORD_TRAP715",
                        severity="error",
                        entry=entry_name,
                        insn_index=i,
                        location=_format_loc(insn),
                        opcode=op,
                        message=(
                            f"RD13 P0: {op} passes negative coordinate `{neg_coord_tok}`; negative-OOB "
                            "UTMASTG/SCATTER4 traps CUDA_ERROR_ILLEGAL_INSTRUCTION (rc=715) on B300 & SM120 "
                            "(whereas positive r >= NROWS silently drops with rc=0) — clamp coords >= 0."
                        ),
                    )
                )

        # Law 51 (RD13 P1): Track tcgen05.alloc (UTCATOMSWS) ncols <= 256 & UVIRTCOUNT.DEALLOC.SMPOOL
        if base == "UVIRTCOUNT" and ({"DEALLOC", "SMPOOL"} & op_mods_u):
            saw_relinquish_alloc_permit = True
        elif base == "UTCATOMSWS":
            al_ops = [p.strip() for p in rest.split(",") if p.strip()]
            ncols_val: int | None = None
            for tok in al_ops[1:]:
                if "[" in tok:
                    continue
                iv = _parse_int_imm(tok)
                if iv is not None:
                    ncols_val = iv
                    break
                tu = tok.upper()
                if tu in ureg_consts:
                    ncols_val = ureg_consts[tu]
                    break
            if ncols_val is not None and 0 < ncols_val <= 256:
                tcgen05_alloc_ncols.append((i, ncols_val))

        # Law 56 (RD14 P0 LL-8): Same-kernel SUST -> TLD/TEX/TLD4 silent stale-L1 hazard (CCTL.IVALL-immune!)
        if base == "SUST":
            if first_sust_idx is None:
                first_sust_idx = i
        elif first_sust_idx is not None:
            if base == "CCTL":
                saw_cctl_after_sust = True
            elif base in ("MEMBAR", "FENCE"):
                saw_membar_after_sust = True
            elif base in ("TLD", "TEX", "TLD4"):
                sust_to_tld_stale_l1_hazards += 1
                s_ins = insns[first_sust_idx]
                fence_note = (
                    " (even across CCTL.IVALL/MEMBAR — CCTL.IVALL wipes ONLY the LDG L1 tag domain!)"
                    if (saw_cctl_after_sust or saw_membar_after_sust)
                    else " (CCTL.IVALL wipes ONLY the LDG L1 tag domain, leaving TLD/TEX/TLD4 resident!)"
                )
                findings.append(
                    AuditFinding(
                        law_id="SUST_TO_TLD_STALE_L1",
                        severity="error",
                        entry=entry_name,
                        insn_index=i,
                        location=_format_loc(insn),
                        opcode=f"{s_ins['op']} -> {op}",
                        message=(
                            f"RD14 P0 (LL-8): Same-kernel {op} reads surface data after {s_ins['op']} "
                            f"at {_format_loc(s_ins)}{fence_note}; returns 16/16 OLD across every "
                            "in-kernel fence and CCTL variant on B300 & SM120 — exact cures are SULD "
                            "(same kernel: 132c, 16/16 NEW) or a kernel launch boundary."
                        ),
                    )
                )

        # Law 57 (RD14 P0 LL-9): Pipe-pair-dependent P0-carry stall floor (zero interlock, Y=0/1, W=1/4):
        # intra-Port-B IADD3/IADD3.X -> IADD3.X >= S04; cross-pipe IADD3/IADD3.X -> IMAD.X >= S05!
        if base in ("BAR", "BSYNC"):
            carry_pred_defs.clear()
            imad_wide_rdhi_defs.clear()
        else:
            c_dst, c_src = _parse_carry_pred_io(op_upper, rest)
            if insn["has_ctrl"] and "X" in op_mods_u and base in ("IADD3", "IMAD") and c_src:
                for p_in in sorted(c_src):
                    if p_in in carry_pred_defs:
                        p_idx, p_kind, acc_st = carry_pred_defs[p_in]
                        req_st = 5 if base == "IMAD" else 4
                        if acc_st < req_st:
                            p0_carry_stall_hazards += 1
                            p_ins = insns[p_idx]
                            findings.append(
                                AuditFinding(
                                    law_id="P0_CARRY_IADD3_IMAD_X_S05",
                                    severity="error",
                                    entry=entry_name,
                                    insn_index=i,
                                    location=_format_loc(insn),
                                    opcode=f"{p_ins['op']} -> {op}",
                                    message=(
                                        f"RD14 P0 (LL-9): Carry predicate `{p_in}` RAW gap {p_kind} "
                                        f"(at {_format_loc(p_ins)}) -> {op} is {acc_st}c (< S{req_st:02d} "
                                        "B300 silicon floor, zero hardware interlock at Y=0/1, W=1/4); "
                                        "IADD3/IADD3.X -> IADD3.X requires >= S04, whereas cross-pipe "
                                        "Port-B -> Class-A IADD3 -> IMAD.X FAILS 32/32 at S04 and requires >= S05."
                                    ),
                                )
                            )
            # Clear predicates overwritten by *SETP / PLOP3 / non-IADD3 carry producers
            if base.endswith("SETP") or base == "PLOP3":
                for tok in [p.strip() for p in rest.split(",") if p.strip()][:2]:
                    mp = re.fullmatch(r"!?P([0-6])", tok.upper())
                    if mp:
                        carry_pred_defs.pop(f"P{mp.group(1)}", None)
            for pd in c_dst:
                if base == "IADD3":
                    carry_pred_defs[pd] = (i, "IADD3.X" if "X" in op_mods_u else "IADD3", 0)
                else:
                    carry_pred_defs.pop(pd, None)
            if carry_pred_defs:
                step_c = max(1, int(insn["stall"])) if insn["has_ctrl"] else 1
                carry_pred_defs = {
                    pk: (pi, pkind, ast + step_c)
                    for pk, (pi, pkind, ast) in carry_pred_defs.items()
                    if (ast + step_c) < 5
                }

            # Law 58 (RD14 P0 LL-11): IMAD.HI* with odd non-RZ Rc hard-traps CUresult = 715!
            if base == "IMAD" and "HI" in op_mods_u:
                hi_rc = _parse_imad_hi_rc(op_upper, rest)
                if hi_rc is not None and (int(hi_rc[1:]) % 2 == 1):
                    imad_hi_odd_rc_traps += 1
                    findings.append(
                        AuditFinding(
                            law_id="IMAD_HI_ODD_RC_TRAP715",
                            severity="error",
                            entry=entry_name,
                            insn_index=i,
                            location=_format_loc(insn),
                            opcode=op,
                            message=(
                                f"RD14 P0 (LL-11): {op} uses odd 3rd source register `{hi_rc}` "
                                "(Rc % 2 == 1, non-RZ); IMAD.HI reads 64-bit pair R[c+1:c] and "
                                "hard-traps CUDA_ERROR_ILLEGAL_INSTRUCTION (CUresult = 715) on odd Rc — "
                                "align Rc to an even register (or RZ)."
                            ),
                        )
                    )

            # Law 59 (RD14 P0 LL-11): IMAD.WIDE Rd_hi (Rd+1) -> Ra/Rb < 4c silent corruption hole!
            if imad_wide_rdhi_defs and insn["has_ctrl"]:
                for slot_idx, sreg, _has_ru in src_gprs:
                    if slot_idx in (0, 1) and sreg in imad_wide_rdhi_defs:
                        w_idx, w_gap = imad_wide_rdhi_defs[sreg]
                        if w_gap < 4:
                            imad_wide_rdhi_s04_hazards += 1
                            w_ins = insns[w_idx]
                            port_nm = "Ra" if slot_idx == 0 else "Rb"
                            findings.append(
                                AuditFinding(
                                    law_id="IMAD_WIDE_RDHI_S04",
                                    severity="error",
                                    entry=entry_name,
                                    insn_index=i,
                                    location=_format_loc(insn),
                                    opcode=f"{w_ins['op']} -> {op}",
                                    message=(
                                        f"RD14 P0 (LL-11): {op} reads IMAD.WIDE high half `{sreg}` (Rd+1 "
                                        f"from {_format_loc(w_ins)}) via {port_nm} at gap {w_gap}c (< S04 "
                                        "floor); fused IMAD.WIDE has a 3-tier bypass (Rd->Rc 4.24c [S>=1], "
                                        "Rd_lo->Ra 7.14c [S>=1], Rd_hi->Ra/Rb 9.14c [S>=4]) with 26/32 "
                                        "SILENT CORRUPTION at S01..S03 — enforce >= S04."
                                    ),
                                )
                            )
            for dg in dst_gprs:
                imad_wide_rdhi_defs.pop(dg, None)
            if base == "IMAD" and "WIDE" in op_mods_u:
                w_ops = [p.strip() for p in rest.split(",") if p.strip()]
                if w_ops:
                    dm_w = _VEC_REG_SRC_RE.match(w_ops[0])
                    if dm_w and dm_w.group(1) != "RZ":
                        imad_wide_rdhi_defs[f"R{int(dm_w.group(1)[1:]) + 1}"] = (i, 0)
            if imad_wide_rdhi_defs:
                step_w = max(1, int(insn["stall"])) if insn["has_ctrl"] else 1
                imad_wide_rdhi_defs = {
                    rk: (wi, wg + step_w)
                    for rk, (wi, wg) in imad_wide_rdhi_defs.items()
                    if (wg + step_w) < 4
                }

        # Law 60 (RD14 P1 LL-13): Track vector SFU POPC/FLO/BREV vs uniform UDP UPOPC/UFLO/UBREV
        if base in SFU_BITOPS:
            sfu_bitops_ops += 1
            if first_sfu_bitop_idx is None:
                first_sfu_bitop_idx = i
        elif base in UDP_BITOPS:
            udp_bitops_ops += 1

        # Law 61 (RD14 P1 MM-4): Track ptxas static NOP-padded DFMA (64c pad vs 54.0c unpadded B300 pipe)
        if base == "DFMA":
            dfma_ops += 1
            j_nop = i + 1
            nop_cnt = 0
            pad_cyc = int(insn["stall"]) if insn["has_ctrl"] else 1
            while j_nop < n and bb_id[j_nop] == bb_id[i] and insns[j_nop]["op"].upper().split(".")[0] == "NOP":
                nop_cnt += 1
                pad_cyc += int(insns[j_nop]["stall"]) if insns[j_nop]["has_ctrl"] else 1
                j_nop += 1
            if (nop_cnt >= 1 and pad_cyc >= 16) or nop_cnt >= 2:
                dfma_padded_ops += 1
                if first_dfma_padded_idx is None:
                    first_dfma_padded_idx = i
                if pad_cyc > max_dfma_pad_cycles:
                    max_dfma_pad_cycles = pad_cyc

    if shfl_bfly_fmnmx > 0 and credux_max_f32 == 0:
        findings.append(
            AuditFinding(
                law_id="SCALAR_FP32_OR_SHFL_MAX",
                severity="warn",
                entry=entry_name,
                insn_index=0,
                location=entry_name,
                opcode="SHFL.BFLY+FMNMX",
                message=(
                    f"Detected {shfl_bfly_fmnmx} SHFL.BFLY+FMNMX warp-max stage(s) with 0 "
                    "CREDUX.MAX.F32; replace with redux.sync.max.f32 (8c UR / 10c R, 1/2 rate, "
                    "0 Q_hw=4 knee, up to 4.04x faster & 8.13x lower pJ_dyn / 6.66x lower pJ_tot)."
                ),
            )
        )

    # Law 7b: Hot loops dominated by scalar FP32 alongside MUFU.EX2 with no FFMA2 packing
    sc_eff = scalar_fp32_loop if scalar_fp32_loop > 0 else scalar_fp32_all
    pk_eff = packed_fp32_loop if packed_fp32_loop > 0 else packed_fp32_all
    if mufu_ex2_f32 > 0 and sc_eff >= scalar_fp32_loop_threshold and pk_eff == 0:
        findings.append(
            AuditFinding(
                law_id="SCALAR_FP32_OR_SHFL_MAX",
                severity="warn",
                entry=entry_name,
                insn_index=0,
                location=entry_name,
                opcode="FFMA/FMUL/FADD",
                message=(
                    f"Kernel issues {sc_eff} scalar FP32 ops alongside {mufu_ex2_f32} MUFU.EX2 "
                    "with 0 packed FFMA2/FMUL2/FADD2; pack into fma/mul/add.rn.f32x2 to "
                    "eliminate SMSP dispatch starvation."
                ),
            )
        )

    # Law 4: Hot-loop FFMA2/FMUL2/FADD2 3-distinct-vector-register RF read-port wall (0% .reuse)
    if (
        ffma2_3vec_no_reuse_loop >= ffma2_no_reuse_loop_threshold
        and ffma2_3vec_with_reuse_loop == 0
        and first_ffma2_no_reuse_idx is not None
    ):
        first_insn = insns[first_ffma2_no_reuse_idx]
        ffma2_span = innermost_loop[first_ffma2_no_reuse_idx]
        has_lds128_in_loop = bool(ffma2_span is not None and loop_lds128_indices.get(ffma2_span))
        lds_caveat = (
            " CAUTION (#024): loop contains LDS.128 — naive h0->h1 (Y=0->Y=1) patching on "
            "LDS.128-backed FFMA2 loops regresses -3.7% by starving multi-warp LDS pacing; "
            "prefer FFMA2_R_R_UR_R instead of forcing Y=1."
            if has_lds128_in_loop
            else " Note (#024): avoid naive h0->h1 (Y=0->Y=1) patching on LDS.128-backed FFMA2 "
            "loops (-3.7% regression); prefer FFMA2_R_R_UR_R."
        )
        findings.append(
            AuditFinding(
                law_id="FFMA2_NO_REUSE_RF_WALL",
                severity="warn",
                entry=entry_name,
                insn_index=first_ffma2_no_reuse_idx,
                location=_format_loc(first_insn),
                opcode=first_insn["op"],
                message=(
                    f"Hot loop issues {ffma2_3vec_no_reuse_loop} packed FP32 ops with 3 distinct "
                    "vector register sources (Ra, Rb, Rc) and 0% effective .reuse coverage "
                    "(3.00 cy/FFMA2 RF read-port wall: 6.00/12.00 cy at 2w/4w, zero mod-8 bank conflict; "
                    ".reuse + yield=1 hits 2.125 cy/FFMA2 [+41.2%; yield=0 nullifies .reuse]; "
                    "FFMA2_R_R_UR_R hits the 2.00 cy/FFMA2 floor [4.00/8.02 cy, +50.5% vs r=0, +6.4% over .reuse])."
                    + lds_caveat
                ),
            )
        )

    # Law 8: UTCCP (tcgen05.cp) interleaved inside a hot loop containing tcgen05 MMA
    utccp_in_mma_loop = 0
    first_utccp_idx: int | None = None
    interleaved_mma_total = 0
    for span, utccp_idxs in sorted(loop_utccp_indices.items()):
        mma_cnt = loop_mma_counts.get(span, 0)
        if mma_cnt > 0 and utccp_idxs:
            utccp_in_mma_loop += len(utccp_idxs)
            interleaved_mma_total += mma_cnt
            if first_utccp_idx is None or utccp_idxs[0] < first_utccp_idx:
                first_utccp_idx = utccp_idxs[0]
    if utccp_in_mma_loop > 0 and first_utccp_idx is not None:
        first_utccp = insns[first_utccp_idx]
        findings.append(
            AuditFinding(
                law_id="UTCCP_MMA_CONTENTION",
                severity="warn",
                entry=entry_name,
                insn_index=first_utccp_idx,
                location=_format_loc(first_utccp),
                opcode=first_utccp["op"],
                message=(
                    f"Hot loop interleaves {utccp_in_mma_loop} UTCCP (tcgen05.cp) op(s) with "
                    f"{interleaved_mma_total} tcgen05 MMA op(s); tcgen05.cp.128x256b sustains only "
                    "53.7-63.7 B/cy/SM (12.6-14.9x slower than STTM.32x32b.x32, 0% overlap at N=64/128 "
                    "and 50.0% [-32.0c] at N=256) and stalls concurrent tcgen05.mma by +37.2% (STTM "
                    "dual-port adds +1.7%, 200.78 TB/s / 2.53 pJ/B) — prefer UTCCP.32x128b.wx4 "
                    "(8.01c / 76.87 TB/s / 6.00 pJ/B = 2.84x cheaper) or batch outside the MMA loop."
                ),
            )
        )

    # Law 9: Streaming hot loop relying solely on LDG.E.128 without LDG.E.256 / UTMALDG
    if (
        ldg_128_loop >= ldg128_loop_threshold
        and ldg_256_loop == 0
        and utmaldg_loop == 0
        and first_ldg128_loop_idx is not None
    ):
        first_ldg = insns[first_ldg128_loop_idx]
        findings.append(
            AuditFinding(
                law_id="LDG128_HBM3E_BW_GAP",
                severity="info",
                entry=entry_name,
                insn_index=first_ldg128_loop_idx,
                location=_format_loc(first_ldg),
                opcode=first_ldg["op"],
                message=(
                    f"Hot loop relies solely on {ldg_128_loop} LDG.E.128 op(s) with 0 LDG.E.256 / "
                    "UTMALDG; LDG.256 .cs reaches 7,338 GB/s vs 6,215 GB/s for LDG.128 "
                    "(+18.1% on B300 HBM3e)."
                ),
            )
        )

    # Law 11b: Multi-MMA inner loop missing .A_KEEP / .A_REUSE A-Collector bypass
    for span, mma_cnt in sorted(loop_mma_counts.items()):
        if mma_cnt >= acollector_missing_mma_threshold and loop_acollector_ops.get(span, 0) == 0:
            m_idx = loop_mma_first_idx[span]
            m_insn = insns[m_idx]
            findings.append(
                AuditFinding(
                    law_id="ACOLLECTOR_COMMIT_FLUSH",
                    severity="info",
                    entry=entry_name,
                    insn_index=m_idx,
                    location=_format_loc(m_insn),
                    opcode=m_insn["op"],
                    message=(
                        f"Multi-MMA inner loop issues {mma_cnt} tcgen05 MMA op(s) with 0 .A_KEEP/.A_REUSE "
                        "modifiers; enabling .collector::a::{fill, use, lastuse} when sharing Operand A "
                        "across N-tiles yields +5.6%..+7.7% E2E throughput and -6.6%..-11.4% energy."
                    ),
                )
            )

    # Law 12: 2CTA MMA + LDS.128 inner-loop symmetric 2.13x SMEM read cliff
    lds128_in_2cta_loop = 0
    first_lds128_2cta_idx: int | None = None
    for span, lds_idxs in sorted(loop_lds128_indices.items()):
        if loop_2cta_mma_counts.get(span, 0) > 0 and lds_idxs:
            lds128_in_2cta_loop += len(lds_idxs)
            if first_lds128_2cta_idx is None or lds_idxs[0] < first_lds128_2cta_idx:
                first_lds128_2cta_idx = lds_idxs[0]
    if lds128_in_2cta_loop > 0 and first_lds128_2cta_idx is not None:
        first_lds = insns[first_lds128_2cta_idx]
        findings.append(
            AuditFinding(
                law_id="TWO_CTA_LDS128_CONTENTION",
                severity="warn",
                entry=entry_name,
                insn_index=first_lds128_2cta_idx,
                location=_format_loc(first_lds),
                opcode=first_lds["op"],
                message=(
                    f"Inner loop executes {lds128_in_2cta_loop} LDS.128 op(s) concurrently with 2CTA MMA; "
                    "B300 cta_group::2 incurs a symmetric 2.13x SMEM read cliff on both Leader and "
                    "Follower SMs (STS.128, LDTM, and MUFU remain uncontended)."
                ),
            )
        )

    # Law 13: USETMAXREG + high LDL/STL spill count (ptxas CFG-reconvergence trap)
    total_spills = ldl_total + stl_total
    if usetmaxnreg_ops > 0 and total_spills >= setmaxnreg_spill_threshold and first_usetmaxnreg_idx is not None:
        u_insn = insns[first_usetmaxnreg_idx]
        findings.append(
            AuditFinding(
                law_id="SETMAXNREG_SPILL_MERGE_TRAP",
                severity="error",
                entry=entry_name,
                insn_index=first_usetmaxnreg_idx,
                location=_format_loc(u_insn),
                opcode=u_insn["op"],
                message=(
                    f"Kernel emits {usetmaxnreg_ops} USETMAXREG op(s) alongside {total_spills} LDL/STL "
                    f"({ldl_total} LDL, {stl_total} STL) spill ops; indicates ptxas CFG reconvergence "
                    "taking min(inc, dec) at __syncthreads() — separate warpgroups into disjoint "
                    "non-reconverging CFGs synchronized via named bar.sync barriers for 0 LDL/STL."
                ),
            )
        )

    # Law 14: Heavy LDL/STL local-memory spill loop risking 5.04x L1->L2 spill cliff
    if ldl_stl_loop >= ldl_stl_loop_threshold or (usetmaxnreg_ops == 0 and total_spills >= 64):
        spill_idx = first_ldl_stl_loop_idx if first_ldl_stl_loop_idx is not None else 0
        spill_insn = insns[spill_idx] if insns else None
        findings.append(
            AuditFinding(
                law_id="LDL_STL_L1_SPILL_CLIFF",
                severity="warn",
                entry=entry_name,
                insn_index=spill_idx,
                location=_format_loc(spill_insn) if spill_insn is not None else entry_name,
                opcode=spill_insn["op"] if spill_insn is not None else "LDL/STL",
                message=(
                    f"Heavy local-memory register spilling ({ldl_stl_loop} in-loop, {total_spills} total "
                    f"LDL/STL) risks B300's 5.04x L1->L2 spill cliff (47.8 -> 241.1 cy/sector) past "
                    "~56 spilled regs/thread under >= 192 KB SMEM (3.25x on SM120); apply disjoint-CFG "
                    "setmaxnreg phase-morphing or reduce live registers."
                ),
            )
        )

    # Law 15: PDL LDG.*.CONSTANT hoisted above ACQBULK
    if pdl_ldg_const_before_acqbulk > 0 and first_pdl_ldg_const_idx is not None:
        c_insn = insns[first_pdl_ldg_const_idx]
        findings.append(
            AuditFinding(
                law_id="PDL_LDG_CONSTANT_ABOVE_ACQBULK",
                severity="error",
                entry=entry_name,
                insn_index=first_pdl_ldg_const_idx,
                location=_format_loc(c_insn),
                opcode=c_insn["op"],
                message=(
                    f"Detected {pdl_ldg_const_before_acqbulk} LDG.*.CONSTANT load(s) before ACQBULK "
                    "(griddepcontrol.wait); safe ONLY for immutable static weights — if reading any "
                    "predecessor-written dynamic buffer, const __restrict__ / __ldg / ld.global.nc "
                    "hoisting above ACQBULK causes silent stale-data corruption (max_err up to 0.986)."
                ),
            )
        )

    # Law 17 (RD12 update): Back-to-back STS.128 / STSM.*.4 B300 7/8 store throttle (Q_hw=14)
    if b2b_sts128_pairs > 0 and first_b2b_sts128_idx is not None:
        s_insn = insns[first_b2b_sts128_idx]
        findings.append(
            AuditFinding(
                law_id="B300_STS128_THROTTLE",
                severity="warn",
                entry=entry_name,
                insn_index=first_b2b_sts128_idx,
                location=_format_loc(s_insn),
                opcode=s_insn["op"],
                message=(
                    f"Detected {b2b_sts128_pairs} back-to-back STS.128/STSM.*.4 pair(s) hitting "
                    "B300's hardwired 7/8 (112.0 B/cy/SM, MIO FIFO Q_hw=14) SMEM store throttle; "
                    "split into 2x STSM.x2 (-5.63% pJ_tot/B) or 2x STS.64 (-4.68% pJ_tot/B, +4c/op "
                    "through M=24) to restore full 128.0 B/cy/SM (+14.28% BW; 1:1 LDS+STS also hides it)."
                ),
            )
        )

    # Law 18: LDG.*.LTC256B over-fetch anti-pattern
    if ldg_ltc256b_ops > 0 and first_ldg_ltc256b_idx is not None:
        l256_insn = insns[first_ldg_ltc256b_idx]
        findings.append(
            AuditFinding(
                law_id="LDG_LTC256B_OVERFETCH",
                severity="warn",
                entry=entry_name,
                insn_index=first_ldg_ltc256b_idx,
                location=_format_loc(l256_insn),
                opcode=l256_insn["op"],
                message=(
                    f"Detected {ldg_ltc256b_ops} LDG.*.LTC256B load(s); L2::256B saturates HBM3e "
                    "with -33%..-37% BW collapse (2.64x mJ/GB) on sparse gathers and 0.0% sequential "
                    "gain on B300 — use explicit L2::64B (LDG.E.LTC64B) on <=64 B sparse gathers "
                    "(-112.6..-153.6 W GPU / -59.1..-79.0 W HBM3e) or L2::128B on dense streams."
                ),
            )
        )

    # Law 19: Bare LDG.E.{NA,CS}.{64,128} without .ENL2 or explicit createpolicy desc[UR] (RD8 Note #028)
    if ldg_bare_na128_ops > 0 and first_ldg_bare_na128_idx is not None:
        na_insn = insns[first_ldg_bare_na128_idx]
        na_only = ldg_bare_na128_ops - ldg_bare_cs128_ops
        breakdown_parts: list[str] = []
        if na_only > 0:
            breakdown_parts.append(f"{na_only}x .NA")
        if ldg_bare_cs128_ops > 0:
            breakdown_parts.append(f"{ldg_bare_cs128_ops}x .CS")
        breakdown = f" ({', '.join(breakdown_parts)})" if breakdown_parts else ""
        findings.append(
            AuditFinding(
                law_id="LDG_BARE_NA128_L2_EF_TRAP",
                severity="warn",
                entry=entry_name,
                insn_index=first_ldg_bare_na128_idx,
                location=_format_loc(na_insn),
                opcode=na_insn["op"],
                message=(
                    f"Detected {ldg_bare_na128_ops} bare LDG.E.{{NA,CS}}.{{64,128}} load(s){breakdown} "
                    "without .ENL2 or an explicit createpolicy desc[UR]; ptxas omits .ENL2 on .v4/.v2, "
                    "silently demoting L2 fills to a 1/16-way .EF partition and spilling to HBM3e "
                    "(.NA: 3.44x dyn pJ/B, 63.7% MemUtil; .CS: 2.28x dyn pJ/B, 41.1% MemUtil; RD8 Note #028). "
                    "Attach createpolicy.fractional.L2::evict_normal (desc[0x16f00000_00000000]: "
                    "rescues -68.1% energy / 2.72x BW / 0.0% MemUtil) or L2::evict_last "
                    "(desc[0x14f00000_00000000]), or upgrade to .v8 (.ENL2.256)."
                ),
            )
        )

    # Law 20: B300 halved 32 KB/TPC L1 I$ cliff (and 128 KB/GPC shared L1.5 I$ cliff)
    if text_bytes > l1_icache_budget_bytes:
        kb = text_bytes / 1024.0
        l15_note = (
            " (also exceeds both chips' shared 128 KB/GPC L1.5 I$!)"
            if text_bytes > B300_L15_ICACHE_BYTES
            else ""
        )
        findings.append(
            AuditFinding(
                law_id="B300_L1_ICACHE_32KB_CLIFF",
                severity="warn",
                entry=entry_name,
                insn_index=0,
                location=entry_name,
                opcode=".text",
                message=(
                    f"Kernel .text is {text_bytes} B ({kb:.1f} KB), exceeding B300's halved "
                    f"{l1_icache_budget_bytes // 1024} KB/TPC L1 I${l15_note}; triggers 2.46x W=1 "
                    "miss penalty at 48 KB (+7%..+46% on low-occupancy warp-spec roles and "
                    "+14%..+64% on branchy W<=16 kernels; straight-line Flash-like loops <=1.4%)."
                ),
            )
        )

    # Law 21: 2-MUFU EX2 + RCP elementwise SiLU/GELU anti-pattern
    if mufu_ex2_rcp_pairs > 0 and first_mufu_ex2_rcp_idx is not None:
        er_insn = insns[first_mufu_ex2_rcp_idx]
        findings.append(
            AuditFinding(
                law_id="MUFU_EX2_RCP_SILU_GELU_ANTIPATTERN",
                severity="warn",
                entry=entry_name,
                insn_index=first_mufu_ex2_rcp_idx,
                location=_format_loc(er_insn),
                opcode="MUFU.EX2+MUFU.RCP",
                message=(
                    f"Detected {mufu_ex2_rcp_pairs} elementwise MUFU.EX2 + MUFU.RCP pair(s) "
                    "(2 MUFU ops/element); for SiLU/GELU/sigmoid replace with single-instruction "
                    "MUFU.TANH (tanh.approx.f32: 1.33x-1.73x faster, 15.99 op/cy on both dies)."
                ),
            )
        )

    # Law 26 (#025): CCTL.IVALL inside loops (ld.acquire.gpu spin-poll) & ATOMG dead-dst RZ
    if cctl_ivall_in_loop > 0 and first_cctl_ivall_loop_idx is not None:
        iv_insn = insns[first_cctl_ivall_loop_idx]
        findings.append(
            AuditFinding(
                law_id="UNNECESSARY_CCTL_IVALL_REDUCTION",
                severity="warn",
                entry=entry_name,
                insn_index=first_cctl_ivall_loop_idx,
                location=_format_loc(iv_insn),
                opcode=iv_insn["op"],
                message=(
                    f"Detected {cctl_ivall_in_loop} CCTL.IVALL op(s) inside a loop (from ld.acquire.gpu "
                    "polling); wipes the full 64 KB L1D on every spin (3.75-3.81x refill penalty). "
                    "Poll with ld.relaxed.gpu and emit a single post-loop fence.acquire.gpu only if "
                    "payloads are L1-cached (0 CCTL.IVALL with __ldcg: 1.40x isolated / 3.57x with REDG)."
                ),
            )
        )
    if atomg_dead_dst_ops > 0 and first_atomg_dead_dst_idx is not None:
        at_insn = insns[first_atomg_dead_dst_idx]
        findings.append(
            AuditFinding(
                law_id="UNNECESSARY_CCTL_IVALL_REDUCTION",
                severity="warn",
                entry=entry_name,
                insn_index=first_atomg_dead_dst_idx,
                location=_format_loc(at_insn),
                opcode=at_insn["op"],
                message=(
                    f"Detected {atomg_dead_dst_ops} ATOMG op(s) with dead destination RZ; replace "
                    "with fire-and-forget REDG (49.6 Gops/s, 2.54x over serial / 3.57x with 0-IVALL)."
                ),
            )
        )

    # Law 27 (#024): IMAD.WIDE same-parity (EE/OO) or src0/1==src2 non-dedup RF bank conflicts
    if imad_wide_same_parity_ops > 0 and first_imad_wide_conflict_idx is not None:
        iw_insn = insns[first_imad_wide_conflict_idx]
        findings.append(
            AuditFinding(
                law_id="IMAD_WIDE_SAME_PARITY_SRC",
                severity="warn",
                entry=entry_name,
                insn_index=first_imad_wide_conflict_idx,
                location=_format_loc(iw_insn),
                opcode=iw_insn["op"],
                message=(
                    f"Detected {imad_wide_same_parity_ops} uncached IMAD.WIDE RF bank conflict(s) "
                    f"(first: {first_imad_wide_conflict_desc}); same-parity EE/OO src0/src1 incurs "
                    "+25% (5c vs 4c) and Blackwell does zero src0/1==src2_pair deduplication — pair "
                    "opposite-parity (EO/OE) sources or warm .reuse with hi[45]=1."
                ),
            )
        )

    # Law 28 (RD10 update): B300 128-bit aligned quad URF read-port conflict (|{UR_i >> 2}| >= 3)
    if urf_128b_quad_conflicts > 0 and first_urf_quad_idx is not None:
        uq_insn = insns[first_urf_quad_idx]
        findings.append(
            AuditFinding(
                law_id="URF_128B_QUAD_CONFLICT",
                severity="warn",
                entry=entry_name,
                insn_index=first_urf_quad_idx,
                location=_format_loc(uq_insn),
                opcode=uq_insn["op"],
                message=(
                    f"Detected {urf_128b_quad_conflicts} uniform ALU op(s) spanning >=3 distinct "
                    f"128-bit URF quads UR[4k:4k+3] (max {max_urf_quads_seen} quads); B300 obeys "
                    "T_B300 = max(2, |{UR_i >> 2}|) (<=2Q hits 0.466 wops/cy; 3Q drops to 0.320, "
                    "+45.6% 2Q win; SM120 obeys T_SM120 = max(1, #q) — co-locate URs inside <=2 quads)."
                ),
            )
        )

    # Law 42 (RD12 P1): B300 physical bit 17 / 128 KiB (0x20000) dual-partition TMA SMEM split
    all_tma_spans = set(loop_tma_g2s_offs) | set(loop_tma_s2g_offs)
    for span in sorted(all_tma_spans):
        for direction, tma_list, warp_list in (
            ("W+W (TMA G2S + STS/STSM)", loop_tma_g2s_offs.get(span, ()), loop_warp_sts_offs.get(span, ())),
            ("R+R (TMA S2G + LDS/LDSM)", loop_tma_s2g_offs.get(span, ()), loop_warp_lds_offs.get(span, ())),
        ):
            if not tma_list or not warp_list:
                continue
            for t_idx, t_off in tma_list:
                t_half17 = (t_off >> 17) & 1
                conflict_w = next(
                    ((w_idx, w_off) for w_idx, w_off in warp_list if ((w_off >> 17) & 1) == t_half17),
                    None,
                )
                if conflict_w is not None:
                    w_idx, w_off = conflict_w
                    tma_smem_bit17_conflicts += 1
                    t_ins = insns[t_idx]
                    sm120_note = (
                        " (NOTE: SM120's bit-16 / 64 KiB 0x10000 split FAILS flat on B300: delta=0.00 B/cy!)"
                        if ((t_off ^ w_off) & 0x10000) != 0
                        else ""
                    )
                    findings.append(
                        AuditFinding(
                            law_id="B300_TMA_SMEM_BIT17_CONFLICT",
                            severity="warn",
                            entry=entry_name,
                            insn_index=t_idx,
                            location=_format_loc(t_ins),
                            opcode=f"{t_ins['op']} + {insns[w_idx]['op']}",
                            message=(
                                f"Same-direction concurrent {direction} places TMA SMEM offset 0x{t_off:x} "
                                f"and warp SMEM offset 0x{w_off:x} in the SAME B300 128 KiB partition "
                                f"(bit 17 = {t_half17}); B300 splits strictly at physical bit 17 / 128 KiB "
                                f"(0x20000) to unlock 157.7-191.6 B/cy{sm120_note}"
                            ),
                        )
                    )
                    break

    # Law 46 (RD13 P0): Mixed partial-count BAR 0 + full-CTA BAR 0 Trap 715
    if bar0_full_idx is not None and bar0_partial_indices:
        for b_idx in bar0_partial_indices:
            bar0_partial_count_traps += 1
            b_ins = insns[b_idx]
            findings.append(
                AuditFinding(
                    law_id="BAR0_PARTIAL_COUNT_TRAP715",
                    severity="error",
                    entry=entry_name,
                    insn_index=b_idx,
                    location=_format_loc(b_ins),
                    opcode=b_ins["op"],
                    message=(
                        f"RD13 P0: Kernel mixes partial-count {b_ins['op']} (BAR 0) with full-CTA "
                        f"BAR 0 (__syncthreads at {_format_loc(insns[bar0_full_idx])}); triggers "
                        "CUDA_ERROR_ILLEGAL_INSTRUCTION (rc=715) on B300 & SM120 whenever subgroups "
                        "exit asynchronously. Reserve BAR 0 exclusively for __syncthreads() and use BAR 1..15."
                    ),
                )
            )

    # Law 47b (RD13 P0): 3-WG CTAPOOL = 504 hard hardware cap
    if len(usetmaxnreg_role_counts) == 3:
        reg_sum = sum(c for _, c in usetmaxnreg_role_counts)
        if reg_sum > BLACKWELL_3WG_CTAPOOL_MAX_REGS:
            three_wg_ctapool_504_violations += 1
            u3_idx = usetmaxnreg_role_counts[-1][0]
            u3_ins = insns[u3_idx]
            counts_s = "+".join(str(c) for _, c in usetmaxnreg_role_counts)
            findings.append(
                AuditFinding(
                    law_id="THREE_WG_CTAPOOL_504_CAP",
                    severity="error",
                    entry=entry_name,
                    insn_index=u3_idx,
                    location=_format_loc(u3_ins),
                    opcode=u3_ins["op"],
                    message=(
                        f"RD13 P0 (II-6): 3-WG USETMAXREG role sum {counts_s} = {reg_sum} exceeds "
                        f"Blackwell's hard 3-WG CTAPOOL ceiling of {BLACKWELL_3WG_CTAPOOL_MAX_REGS} "
                        "(3x168); any sum > 504 (e.g. 160+176+176=512) silently spins TRY_ALLOC forever!"
                    ),
                )
            )

    # Law 50 (RD13 P1): B300 UTMALDG.3D.W128 sparse-stride & 1024 B alignment check
    if utmaldg_w128_offsets:
        w128_non_none = [(idx, off) for idx, off in utmaldg_w128_offsets if off is not None]
        flagged_w128 = False
        for k in range(1, len(w128_non_none)):
            prev_off = w128_non_none[k - 1][1]
            cur_idx, cur_off = w128_non_none[k]
            delta = abs(cur_off - prev_off)
            if 0 < delta < 16384:
                utmaldg_w128_sparse_stride_warns += 1
                w_ins = insns[cur_idx]
                findings.append(
                    AuditFinding(
                        law_id="UTMALDG_3D_W128_SPARSE_STRIDE",
                        severity="warn",
                        entry=entry_name,
                        insn_index=cur_idx,
                        location=_format_loc(w_ins),
                        opcode=w_ins["op"],
                        message=(
                            f"RD13 P1: Consecutive UTMALDG.3D.W128 SMEM stage stride is {delta} B (< 16,384 B); "
                            "verify C_bytes >= swz_span or allocate 2x sparse-stride SMEM (8,192 B @ C=32 B, "
                            "SWZ_64B; 16,384 B @ C=64 B, SWZ_128B) and size expect_tx to (128 + 4*wHalo)*C_bytes."
                        ),
                    )
                )
                flagged_w128 = True
                break
        if not flagged_w128:
            for cur_idx, cur_off in w128_non_none:
                if (cur_off % 1024) != 0:
                    utmaldg_w128_sparse_stride_warns += 1
                    w_ins = insns[cur_idx]
                    findings.append(
                        AuditFinding(
                            law_id="UTMALDG_3D_W128_SPARSE_STRIDE",
                            severity="warn",
                            entry=entry_name,
                            insn_index=cur_idx,
                            location=_format_loc(w_ins),
                            opcode=w_ins["op"],
                            message=(
                                f"RD13 P1: UTMALDG.3D.W128 SMEM offset 0x{cur_off:x} is not 1,024 B aligned "
                                "(SWZ_128B full swizzle period); verify alignment and sparse-stride footprint "
                                "(128 + 4*wHalo)*max(C_bytes, swz_span)."
                            ),
                        )
                    )
                    break

    # Law 51 (RD13 P1): Mandatory tcgen05.relinquish_alloc_permit for ncols <= 256
    if tcgen05_alloc_ncols and not saw_relinquish_alloc_permit:
        al_idx, ncols_v = tcgen05_alloc_ncols[0]
        al_ins = insns[al_idx]
        tcgen05_missing_relinquish_warns += 1
        findings.append(
            AuditFinding(
                law_id="TCGEN05_MISSING_RELINQUISH_ALLOC_PERMIT",
                severity="warn",
                entry=entry_name,
                insn_index=al_idx,
                location=_format_loc(al_ins),
                opcode=al_ins["op"],
                message=(
                    f"RD13 P1: tcgen05.alloc ({al_ins['op']}) requests ncols={ncols_v} <= 256 without "
                    "emitting UVIRTCOUNT.DEALLOC.SMPOOL (tcgen05.relinquish_alloc_permit); relinquishing "
                    "the permit unlocks floor(512/ncols) CTAs/SM (1->4 @ 128 cols, 1->2 @ 256 cols) for "
                    "+32%..+48% BF16/FP8 GEMM throughput (617 TF BF16 / 1,029-1,057 TF FP8)."
                ),
            )
        )

    # Law 60 (RD14 P1 LL-13): Vector SFU POPC/FLO/BREV -> uniform UDP UPOPC/UFLO/UBREV offload advisory
    if sfu_bitops_ops > 0 and udp_bitops_ops == 0 and first_sfu_bitop_idx is not None:
        sb_ins = insns[first_sfu_bitop_idx]
        findings.append(
            AuditFinding(
                law_id="UDP_BITOPS_OFFLOAD_ADVISORY",
                severity="info",
                entry=entry_name,
                insn_index=first_sfu_bitop_idx,
                location=_format_loc(sb_ins),
                opcode=sb_ins["op"],
                message=(
                    f"RD14 P1 (LL-13): Kernel issues {sfu_bitops_ops} vector SFU bit-op(s) "
                    "(POPC/FLO/BREV: 18.0c, 0.125/cy/SMSP, 0% overlap w/ MUFU) with 0 uniform "
                    "UPOPC/UFLO/UBREV; offloading uniform bit-counting to B300 UDP delivers 4.23x "
                    "lower latency (4.25c), 3.85x throughput (0.481/cy/SMSP), 100% SFU overlap "
                    "(0.998), and 23-56x lower pJ_dyn (UPOPC 2.53 vs 142.6, UFLO 3.13 vs 104.2, "
                    "UBREV 9.33 vs 216.2 pJ_dyn; -69.7%..-76.3% pJ_tot)."
                ),
            )
        )

    # Law 61 (RD14 P1 MM-4): ptxas static NOP-padded DFMA vs 54.0c unpadded B300 SM-shared FP64 pipe
    if dfma_padded_ops > 0 and first_dfma_padded_idx is not None:
        df_ins = insns[first_dfma_padded_idx]
        findings.append(
            AuditFinding(
                law_id="DFMA_PADDED_STATIC_NOP_ADVISORY",
                severity="info",
                entry=entry_name,
                insn_index=first_dfma_padded_idx,
                location=_format_loc(df_ins),
                opcode=df_ins["op"],
                message=(
                    f"RD14 P1 (MM-4): Detected {dfma_padded_ops}/{dfma_ops} DFMA op(s) padded by "
                    f"static NOP sleds (up to {max_dfma_pad_cycles}c static stall); true unpadded "
                    "B300 DFMA hardware latency is 54.0c on an SM-wide shared FP64 pipe (16.0 c/wo; "
                    "55.0c SM120) — stripping ptxas's 64c static NOP pad on ILP=8 DFMA speeds "
                    "W=1 warp/SM by 2.72x (63.20 -> 23.27 c/wo) and saturates full-SM 16.007 c/wo "
                    "at W=2 (1.97x)."
                ),
            )
        )

    # Compute MUFU.EX2 burst hardware cycles per EX2 op
    hw_cyc_per_ex2 = 0.0
    if ex2_indices:
        bursts: list[tuple[int, int, int]] = []
        bs = cur = ex2_indices[0]
        bcnt = 1
        for idx in ex2_indices[1:]:
            if idx - cur <= 24:
                cur = idx
                bcnt += 1
            else:
                if bcnt >= 4:
                    bursts.append((bs, cur, bcnt))
                bs = cur = idx
                bcnt = 1
        if bcnt >= 4:
            bursts.append((bs, cur, bcnt))
        if bursts:
            tot_hw = sum(
                sum(int(insns[j]["hw_stall"]) for j in range(max(0, a - 2), min(n, b + 3)))
                for a, b, _ in bursts
            )
            tot_ex2 = sum(c for _, _, c in bursts)
            hw_cyc_per_ex2 = round(tot_hw / float(max(1, tot_ex2)), 2)

    return KernelAuditResult(
        entry=entry_name,
        source_format=str(entry["source_format"]),
        n_insns=n,
        n_loop_insns=sum(1 for x in in_loop if x),
        loop_hw_cycles=loop_hw_cycles,
        scalar_fp32_loop=scalar_fp32_loop,
        packed_fp32_loop=packed_fp32_loop,
        mufu_ex2_f32=mufu_ex2_f32,
        mufu_ex2_bf16_f16=mufu_ex2_bf16_f16,
        mufu_ex2_b2b_s6=mufu_ex2_b2b_s6,
        mufu_ex2_hw_cyc_per_op=hw_cyc_per_ex2,
        ldtm_32x32b=ldtm_32x32b,
        ldtm_16x256b=ldtm_16x256b,
        ldtm_16x32b_split=ldtm_16x32b_split,
        sttm_16x256b=sttm_16x256b,
        ldtm_max_stat=ldtm_max_stat,
        shfl_bfly_fmnmx=shfl_bfly_fmnmx,
        credux_max_f32=credux_max_f32,
        ffma2_imad_hfma2_d1_arith=ffma2_haz_d1_arith,
        ffma2_imad_hfma2_d1_imad_mov=ffma2_haz_d1_mov,
        ffma2_imad_hfma2_d1_total=ffma2_haz_d1_arith + ffma2_haz_d1_mov,
        findings=tuple(findings),
        sttm_32x32b=sttm_32x32b,
        ffma2_3vec_no_reuse_loop=ffma2_3vec_no_reuse_loop,
        ffma2_3vec_with_reuse_loop=ffma2_3vec_with_reuse_loop,
        utccp_in_mma_loop=utccp_in_mma_loop,
        tcgen05_mma_loop=tcgen05_mma_loop,
        ldg_128_loop=ldg_128_loop,
        ldg_256_loop=ldg_256_loop,
        utmaldg_loop=utmaldg_loop,
        utcomma_k96=utcomma_k96,
        acollector_keep=acollector_keep,
        acollector_reuse=acollector_reuse,
        acollector_commit_flush=acollector_commit_flush,
        two_cta_mma_loop=two_cta_mma_loop,
        lds128_in_2cta_loop=lds128_in_2cta_loop,
        usetmaxnreg_ops=usetmaxnreg_ops,
        ldl_total=ldl_total,
        stl_total=stl_total,
        ldl_stl_loop=ldl_stl_loop,
        text_bytes=text_bytes,
        pdl_ldg_const_before_acqbulk=pdl_ldg_const_before_acqbulk,
        bar_defer_timer_slip_past=bar_defer_timer_slip_past,
        b2b_sts128_pairs=b2b_sts128_pairs,
        ldg_ltc256b_ops=ldg_ltc256b_ops,
        ldg_bare_na128_ops=ldg_bare_na128_ops,
        mufu_ex2_rcp_pairs=mufu_ex2_rcp_pairs,
        rfc_zero_write_snoop_hazards=rfc_zero_write_snoop_hazards,
        sts_to_async_missing_fence_view=sts_to_async_missing_fence_view,
        sttm_hoisted_syncs_arrive=sttm_hoisted_syncs_arrive,
        fence_proxy_alias_ops=fence_proxy_alias_ops,
        cctl_ivall_in_loop=cctl_ivall_in_loop,
        atomg_dead_dst_ops=atomg_dead_dst_ops,
        imad_wide_same_parity_ops=imad_wide_same_parity_ops,
        urf_128b_quad_conflicts=urf_128b_quad_conflicts,
        mov_pipe_flip_hazards=mov_pipe_flip_hazards,
        ldg_bare_cs128_ops=ldg_bare_cs128_ops,
        y1_stall_ge12_hazards=y1_stall_ge12_hazards,
        tcgen05_ur_up_latency_hazards=tcgen05_ur_up_latency_hazards,
        pdl_redundant_fence_preexit=pdl_redundant_fence_preexit,
        nonftz_ex2_wrappers=nonftz_ex2_wrappers,
        bar_defer_stall_lt8=bar_defer_stall_lt8,
        cctl_rml2_ops=cctl_rml2_ops,
        umemsets_non_urz_ops=umemsets_non_urz_ops,
        umemsets_missing_fence_view=umemsets_missing_fence_view,
        utccp_ldtm_raw_hazards=utccp_ldtm_raw_hazards,
        two_cta_sb_war_hazards=two_cta_sb_war_hazards,
        two_cta_multiwarp_allocs=two_cta_multiwarp_allocs,
        b300_bra_stall_lt4=b300_bra_stall_lt4,
        sb_overflow_54_hazards=sb_overflow_54_hazards,
        atoms_cast_spin_ops=atoms_cast_spin_ops,
        atoms_popc_cliff_ops=atoms_popc_cliff_ops,
        tma_smem_bit17_conflicts=tma_smem_bit17_conflicts,
        mufu_packed_non_ex2_traps=mufu_packed_non_ex2_traps,
        cs2r64_stall_lt6_hazards=cs2r64_stall_lt6_hazards,
        cs2ur_b300_traps=cs2ur_b300_traps,
        bar0_partial_count_traps=bar0_partial_count_traps,
        usetmaxnreg_ungated_spins=usetmaxnreg_ungated_spins,
        three_wg_ctapool_504_violations=three_wg_ctapool_504_violations,
        tma_smem_align_128b_traps=tma_smem_align_128b_traps,
        tma_swizzle_0x080_warnings=tma_swizzle_0x080_warnings,
        mbar_expect_tx_20bit_traps=mbar_expect_tx_20bit_traps,
        tma_neg_coord_store_traps=tma_neg_coord_store_traps,
        utmaldg_w128_sparse_stride_warns=utmaldg_w128_sparse_stride_warns,
        tcgen05_missing_relinquish_warns=tcgen05_missing_relinquish_warns,
        bar_defer_arm_d6_hazards=bar_defer_arm_d6_hazards,
        bar_exempt_clobber_hazards=bar_exempt_clobber_hazards,
        async_proxy_dual_exempt_hazards=async_proxy_dual_exempt_hazards,
        sb_first_n_53_freezes=sb_first_n_53_freezes,
        sust_to_tld_stale_l1_hazards=sust_to_tld_stale_l1_hazards,
        p0_carry_stall_hazards=p0_carry_stall_hazards,
        imad_hi_odd_rc_traps=imad_hi_odd_rc_traps,
        imad_wide_rdhi_s04_hazards=imad_wide_rdhi_s04_hazards,
        sfu_bitops_ops=sfu_bitops_ops,
        udp_bitops_ops=udp_bitops_ops,
        dfma_ops=dfma_ops,
        dfma_padded_ops=dfma_padded_ops,
    )


def audit_sass_text(
    text: str,
    *,
    source: str = "<memory>",
    b2b_ex2_stall_threshold: int = 6,
    scalar_fp32_loop_threshold: int = 32,
    ffma2_no_reuse_loop_threshold: int = 4,
    ldg128_loop_threshold: int = 4,
    rlvr_deterministic: bool = False,
    setmaxnreg_spill_threshold: int = 16,
    ldl_stl_loop_threshold: int = 16,
    acollector_missing_mma_threshold: int = 4,
    l1_icache_budget_bytes: int = B300_L1_ICACHE_BYTES,
) -> SassAuditReport:
    """Audit raw `cubit` or `cuobjdump -sass` text against the B300 silicon laws."""
    entries = parse_sass_entries(text)
    results = tuple(
        audit_parsed_entry(
            e,
            b2b_ex2_stall_threshold=b2b_ex2_stall_threshold,
            scalar_fp32_loop_threshold=scalar_fp32_loop_threshold,
            ffma2_no_reuse_loop_threshold=ffma2_no_reuse_loop_threshold,
            ldg128_loop_threshold=ldg128_loop_threshold,
            rlvr_deterministic=rlvr_deterministic,
            setmaxnreg_spill_threshold=setmaxnreg_spill_threshold,
            ldl_stl_loop_threshold=ldl_stl_loop_threshold,
            acollector_missing_mma_threshold=acollector_missing_mma_threshold,
            l1_icache_budget_bytes=l1_icache_budget_bytes,
        )
        for e in entries
    )
    return SassAuditReport(source=source, kernels=results)


def audit_sass_file(
    path: str | Path,
    *,
    b2b_ex2_stall_threshold: int = 6,
    scalar_fp32_loop_threshold: int = 32,
    rlvr_deterministic: bool = False,
) -> SassAuditReport:
    """Audit a `.sass` text file on disk."""
    p = Path(path)
    return audit_sass_text(
        p.read_text(encoding="utf-8", errors="replace"),
        source=str(p),
        b2b_ex2_stall_threshold=b2b_ex2_stall_threshold,
        scalar_fp32_loop_threshold=scalar_fp32_loop_threshold,
        rlvr_deterministic=rlvr_deterministic,
    )


def audit_cubin_file(
    cubin_path: str | Path,
    *,
    cuobjdump_bin: str | None = None,
    b2b_ex2_stall_threshold: int = 6,
    scalar_fp32_loop_threshold: int = 32,
    rlvr_deterministic: bool = False,
) -> SassAuditReport:
    """Disassemble a `.cubin` or fatbin executable via `cuobjdump -sass` and audit it."""
    p = Path(cubin_path)
    if not p.is_file():
        raise FileNotFoundError(f"sass_audit_sm103a: file not found: {p}")
    tool = cuobjdump_bin or shutil.which("cuobjdump") or "/usr/local/cuda/bin/cuobjdump"
    if not os.path.isfile(tool):
        raise FileNotFoundError("sass_audit_sm103a: cuobjdump not found")
    proc = subprocess.run(
        [tool, "-sass", str(p)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"sass_audit_sm103a: cuobjdump failed (rc={proc.returncode}): {proc.stderr[:300]}")
    return audit_sass_text(
        proc.stdout,
        source=str(p),
        b2b_ex2_stall_threshold=b2b_ex2_stall_threshold,
        scalar_fp32_loop_threshold=scalar_fp32_loop_threshold,
        rlvr_deterministic=rlvr_deterministic,
    )


def format_report_table(report: SassAuditReport) -> str:
    """Render a compact ASCII summary table of kernel metrics and findings."""
    lines = [
        f"B300 (sm_103a) SASS Audit: {report.source}",
        (
            f"{'Entry':44s} | {'Insns':5s} | {'ScFP32':6s} | {'PkFP32':6s} | "
            f"{'EX2(32/16)':10s} | {'B2B>=6':6s} | {'HW/EX2':6s} | "
            f"{'LDTM(32/256)':12s} | {'SHFL/CRD':8s} | {'FP2xHaz':7s} | {'Err/Wrn':7s}"
        ),
        "-" * 144,
    ]
    for kr in report.kernels:
        short = kr.entry if len(kr.entry) <= 44 else (kr.entry[:41] + "...")
        lines.append(
            f"{short:44s} | {kr.n_insns:5d} | {kr.scalar_fp32_loop:6d} | {kr.packed_fp32_loop:6d} | "
            f"{kr.mufu_ex2_f32:4d}/{kr.mufu_ex2_bf16_f16:<5d} | {kr.mufu_ex2_b2b_s6:6d} | "
            f"{kr.mufu_ex2_hw_cyc_per_op:6.2f} | "
            f"{kr.ldtm_32x32b:5d}/{kr.ldtm_16x256b:<6d} | "
            f"{kr.shfl_bfly_fmnmx:3d}/{kr.credux_max_f32:<4d} | "
            f"{kr.ffma2_imad_hfma2_d1_total:7d} | "
            f"{kr.error_count:3d}/{kr.warning_count:<3d}"
        )
    if report.total_findings > 0:
        lines.append("")
        info_part = f", {report.total_infos} info" if report.total_infos > 0 else ""
        lines.append(
            f"Findings ({report.total_errors} error(s), {report.total_warnings} warning(s){info_part}):"
        )
        for kr in report.kernels:
            for f in kr.findings[:25]:
                lines.append(
                    f"  [{f.severity.upper():5s}] {f.law_id} {f.entry} @ {f.location} "
                    f"({f.opcode}): {f.message}"
                )
            if len(kr.findings) > 25:
                lines.append(f"  ... ({len(kr.findings) - 25} more finding(s) in {kr.entry})")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Audit sm_103a SASS or cubin binaries against the B300 silicon laws."
    )
    parser.add_argument("target", help="Path to a .sass text file, .cubin, or CUDA binary")
    parser.add_argument("--json", action="store_true", help="Emit structured JSON report")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit with code 1 if any error-level finding is detected",
    )
    parser.add_argument(
        "--strict-warnings",
        action="store_true",
        help="Exit with code 1 if any error or warning finding is detected",
    )
    parser.add_argument(
        "--rlvr-deterministic",
        action="store_true",
        help="Upgrade UTCOMMA K=96 (k_size=1) RLVR divergence findings to error severity",
    )
    parser.add_argument(
        "--cuobjdump",
        default=None,
        help="Explicit path to cuobjdump when auditing a cubin or CUDA executable",
    )
    args = parser.parse_args(argv)

    target = Path(args.target)
    if target.suffix.lower() in (".sass", ".asm", ".txt"):
        report = audit_sass_file(target, rlvr_deterministic=args.rlvr_deterministic)
    else:
        report = audit_cubin_file(
            target, cuobjdump_bin=args.cuobjdump, rlvr_deterministic=args.rlvr_deterministic
        )

    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(format_report_table(report))

    if args.strict_warnings and report.total_findings > 0:
        return 1
    if args.strict and report.total_errors > 0:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
