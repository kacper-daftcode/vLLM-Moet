#!/usr/bin/env python3
"""gen_exl3_wave_x4c_k31 — SM120 x4c-ws8-v3 SASS Generator for Kimi-K3.1-Pro EXL3 MoE Prefill.

Upgrades `/opt/vLLM-Moet/kernels/gen/gen_exl3_wave_x4c_ws8_v3.py` (without modifying upstream) with:
  1. Exact `GMAGIC7` (`GROUPS = 28 = 7 * 4`, `0x92492493` via native SM120 `IMAD.HI.U32`) so K3.1
     `down_proj` (`KDIM=384, NDIM=3584, GROUPS=28, ROUNDS=12`) assembles & verifies cleanly
     alongside `up_proj/gate_proj` (`KDIM=3584, NDIM=384, GROUPS=3, ROUNDS=112`)!
  2. Configurable `X4C_LAYOUT=mmajor|kmajor` (default `mmajor`):
     - `mmajor` reads `[NT, KSLICES, TWORDS]` (`[M/16, K/16, 16*K]` int16) directly — 100%
       identical to `libk31_exl3_moe_sm120.so`'s decode kernel & `.exl3` zero-copy GPU arenas
       (ZERO weight duplication, ZERO transpose, contiguous 96B/128B k-slice GDDR7 reads!).
     - `kmajor` preserves stock `[KSLICES, NT, TWORDS]` exllamav3 layout.

100% Drop-in x4c ABI: `.param u64 d_tr`, `.param u64 d_a`, `.param u64 d_c`, 512 threads,
`.regcount 64` (2 CTAs/SM), `VEC_EPI=1`, `SYM_ALOAD=1`, `KS=2` (24,576 B smem).

Env:
  X4C_BITS=3|4          (default 3)
  X4C_DIR=up|dn         X4C_KDIM  X4C_NDIM  X4C_ENTRY
  X4C_LAYOUT=mmajor|kmajor (default mmajor)
  X4C_KS=2|4            (default 2)
  X4C_VEC_EPI=1|0       (default 1)
  X4C_SYM_ALOAD=1|0     (default 1)
  X4C_STG_EF=0|1        (default 0)
  X4C_LDG_MOD=""|EF|LTC128B  (default "")
"""
import os
import re
import sys

BITS = int(os.environ.get("X4C_BITS", "3"))
assert BITS in (3, 4), BITS
DIR = os.environ.get("X4C_DIR", "up")
assert DIR in ("up", "dn"), DIR
KDIM = int(os.environ.get("X4C_KDIM", "3584" if DIR == "up" else "384"))
NDIM = int(os.environ.get("X4C_NDIM", "384" if DIR == "up" else "3584"))
LAYOUT = os.environ.get("X4C_LAYOUT", "mmajor")
assert LAYOUT in ("mmajor", "kmajor"), LAYOUT
DEFAULT_ENTRY = f"exl3_wave_{'u' if DIR == 'up' else 'd'}k{BITS}cb2"
ENTRY = os.environ.get("X4C_ENTRY", DEFAULT_ENTRY)
KS = int(os.environ.get("X4C_KS", "2"))
assert KS in (2, 4), KS
VEC_EPI = os.environ.get("X4C_VEC_EPI", "1") == "1"
SYM_ALOAD = os.environ.get("X4C_SYM_ALOAD", "1") == "1"
STG_EF = os.environ.get("X4C_STG_EF", "0") == "1"
LDG_MOD = os.environ.get("X4C_LDG_MOD", "")
ALOAD_LTC = os.environ.get("X4C_ALOAD_LTC", "0") == "1"
IMAD_EARLY = os.environ.get("X4C_IMAD_EARLY", "0") == "1"
Y_HMMA = os.environ.get("X4C_WS_Y_HMMA", "1") == "1"
HSI = int(os.environ.get("X4C_WS_HS", "04"), 10)
U64LAT = int(os.environ.get("X4C_U64LAT", "6"))

COLS = 128
assert KDIM % 128 == 0 and NDIM % COLS == 0
GROUPS = NDIM // COLS
KSLICES = KDIM // 16
ROUNDS = KSLICES // KS
assert ROUNDS % 2 == 0 and ROUNDS >= 2
PAIRS = ROUNDS // 2
NT = NDIM // 16
M_OUT = 64
TWORDS = 8 * BITS  # K=3: 24, K=4: 32

if LAYOUT == "mmajor":
    # [NT, KSLICES, TWORDS] uint32 — identical to k31_exl3_moe_sm120.cu decode & .exl3 arenas
    NT_STRIDE = KSLICES * TWORDS
    SLICE_STRIDE = TWORDS
else:
    # [KSLICES, NT, TWORDS] uint32 — stock exllamav3 K-major layout
    NT_STRIDE = TWORDS
    SLICE_STRIDE = NT * TWORDS

SLICE_BYTES = SLICE_STRIDE * 4
ROUND_B_STEP = KS * SLICE_BYTES
A_SLICE_B = 512
A_SLAB_B = KSLICES * A_SLICE_B
A_SLOT_B = 4 * A_SLAB_B
MUL1 = 0x83DCD12D
FSH = 20

B_K_STRIDE = 4096
B_SLOT_STRIDE = KS * B_K_STRIDE
A_OFF = 2 * B_SLOT_STRIDE
A_K_STRIDE = 2048
A_SLOT_STRIDE = KS * A_K_STRIDE
LOOP_SMEM = A_OFF + 2 * A_SLOT_STRIDE
EPI_SMEM = 16384 if VEC_EPI else 32768
SMEM = max(LOOP_SMEM, EPI_SMEM)

_g = GROUPS
GSHIFT = 0
while _g % 2 == 0:
    _g //= 2
    GSHIFT += 1
assert _g in (1, 3, 7), f"Unsupported odd factor {_g} for GROUPS={GROUPS}"
GMAGIC3 = (_g == 3)
GMAGIC7 = (_g == 7)

L = []


def E(s=""):
    L.append(s)


def cc(wait="", rb="-", wb="-", y=False, st=6):
    assert isinstance(st, int) and 1 <= st <= 15, f"stall {st}"
    m = "".join(str(b) if str(b) in wait else "-" for b in range(6))
    return f"[B{m}:R{rb}:W{wb}:{'Y' if y else '-'}:S{st:02d}]"


def I(txt, wait="", rb="-", wb="-", y=False, st=6, lbl=None, cmt=""):
    c = f"  // {cmt}" if cmt else ""
    pref = f"{lbl}:  " if lbl else "    "
    L.append(f"{pref}{cc(wait, rb, wb, y, st)} {txt} ;{c}")


def slot_group(item, slot, group, wait):
    if GMAGIC7:
        # Exact unsigned division by 7 * 2^GSHIFT using IMAD.HI.U32 with ceil(2^34/7) = 0x92492493:
        #   slot  = ((item >> GSHIFT) * 0x92492493 >> 32) >> 2  (exact for all item < 2^31)
        #   group = item - slot * GROUPS
        I(f"SHF.R.U32.HI R{slot}, RZ, {GSHIFT:#x}, R{item}", wait=wait, st=6)
        I(f"IMAD.HI.U32 R{slot}, R{slot}, 0x92492493, RZ", st=6)
        I(f"SHF.R.U32.HI R{slot}, RZ, 0x2, R{slot}", st=6)
        I(f"IMAD R{group}, R{slot}, {(-GROUPS) & 0xffffffff:#x}, R{item}", st=6)
    elif GMAGIC3:
        I(f"SHF.R.U32.HI R{slot}, RZ, {GSHIFT:#x}, R{item}", wait=wait, st=6)
        I(f"IMAD R{slot}, R{slot}, 0xaaab, RZ", st=6)
        I(f"SHF.R.U32.HI R{slot}, RZ, 0x11, R{slot}", st=6)
        I(f"IMAD R{group}, R{slot}, {(-GROUPS) & 0xffffffff:#x}, R{item}", st=6)
    else:
        I(f"SHF.R.U32.HI R{slot}, RZ, {GSHIFT:#x}, R{item}", wait=wait, st=6)
        I(f"LOP3.LUT R{group}, R{item}, {GROUPS - 1:#x}, RZ, 0xc0, !PT", st=6)


LAT_TO_ALU = {"shf": 4, "int": 6, "int8": U64LAT, "hadd": 6, "hmma": 16, "mem": 0}
LAT_TO_HMMA = {"shf": 7, "int": 7, "int8": U64LAT, "hadd": 7, "hmma": 6, "mem": 0}


def it(txt, dsts=(), srcs=(), kind="int", wait="", rb="-", wb="-", y=False, minst=1, cmt=""):
    return (txt, tuple(dsts), tuple(srcs), kind, wait, rb, wb, y, minst, cmt)


def emit_block(items):
    items = [list(x) for x in items]
    for _ in range(64):
        cyc, w, hsrc, changed = 0, {}, {}, False
        for i, x in enumerate(items):
            lat = LAT_TO_HMMA if x[3] == "hmma" else LAT_TO_ALU
            need = 0
            for r in x[2]:
                if r in w:
                    ww, kk = w[r]
                    need = max(need, ww + lat[kk])
            if x[3] not in ("mem", "hmma"):
                for r in x[1]:
                    if r in hsrc:
                        need = max(need, hsrc[r] + 8)
            if need > cyc:
                assert i > 0, f"need>cyc at first item: {x[0]}"
                items[i - 1][8] += need - cyc
                assert items[i - 1][8] <= 15, f"stall>15 before {x[0]} (st={items[i - 1][8]})"
                cyc = need
                changed = True
            for r in x[1]:
                w[r] = (cyc, x[3])
            if x[3] == "hmma":
                for r in x[2]:
                    hsrc[r] = cyc
            cyc += x[8]
        if not changed:
            for txt, dsts, srcs, kind, wait, rb, wb, y, st, cmt in items:
                I(txt, wait=wait, rb=rb, wb=wb, y=y, st=st, cmt=cmt)
            return cyc
    raise AssertionError("auto-stalls did not converge")


# ---------------- MMA role (warps 0..7): 32x32 tile ----------------
MMA_A0, MMA_A1 = 12, 16
MMA_B0, MMA_B1 = 20, 56
MMA_ACC0 = 24


def mma_acc(s_loc, t_loc, f):
    return MMA_ACC0 + (s_loc * 4 + t_loc * 2 + f) * 4


def emit_mma_round_32x32(slot: int):
    seq = []
    a_slot = slot * A_SLOT_STRIDE
    b_slot = slot * B_SLOT_STRIDE
    seq.append(it(f"LDS.128 R{MMA_A0}, [R4+{a_slot:#x}]", kind="mem", wb="0", minst=2))
    seq.append(it(f"LDS.128 R{MMA_B0}, [R5+{b_slot:#x}]", kind="mem", wb="2", minst=2))
    seq.append(it(f"LDS.128 R{MMA_A1}, [R4+{a_slot + 512:#x}]", kind="mem", wb="1", minst=2))
    seq.append(it(f"LDS.128 R{MMA_B1}, [R5+{b_slot + 512:#x}]", kind="mem", wb="3", minst=2))
    for k in range(KS):
        c00_1, c00_0 = mma_acc(0, 0, 1), mma_acc(0, 0, 0)
        c10_1, c10_0 = mma_acc(1, 0, 1), mma_acc(1, 0, 0)
        c01_1, c01_0 = mma_acc(0, 1, 1), mma_acc(0, 1, 0)
        c11_1, c11_0 = mma_acc(1, 1, 1), mma_acc(1, 1, 0)
        seq.append(it(f"HMMA.16816.F32 R{c00_1}, R{MMA_A0}, R{MMA_B0 + 2}, R{c00_1}",
                      dsts=tuple(range(c00_1, c00_1 + 4)), srcs=tuple(range(c00_1, c00_1 + 4)),
                      kind="hmma", wait="02", y=Y_HMMA, minst=HSI))
        seq.append(it(f"HMMA.16816.F32 R{c00_0}, R{MMA_A0}, R{MMA_B0}, R{c00_0}",
                      dsts=tuple(range(c00_0, c00_0 + 4)), srcs=tuple(range(c00_0, c00_0 + 4)),
                      kind="hmma", y=Y_HMMA, minst=HSI))
        seq.append(it(f"HMMA.16816.F32 R{c10_1}, R{MMA_A1}, R{MMA_B0 + 2}, R{c10_1}",
                      dsts=tuple(range(c10_1, c10_1 + 4)), srcs=tuple(range(c10_1, c10_1 + 4)),
                      kind="hmma", wait="1", y=Y_HMMA, minst=HSI))
        seq.append(it(f"HMMA.16816.F32 R{c10_0}, R{MMA_A1}, R{MMA_B0}, R{c10_0}",
                      dsts=tuple(range(c10_0, c10_0 + 4)), srcs=tuple(range(c10_0, c10_0 + 4)),
                      kind="hmma", y=Y_HMMA, minst=HSI))
        if k < KS - 1:
            seq.append(it(f"LDS.128 R{MMA_B0}, [R5+{b_slot + (k + 1) * B_K_STRIDE:#x}]",
                          kind="mem", wb="2", minst=2))
        seq.append(it(f"HMMA.16816.F32 R{c01_1}, R{MMA_A0}, R{MMA_B1 + 2}, R{c01_1}",
                      dsts=tuple(range(c01_1, c01_1 + 4)), srcs=tuple(range(c01_1, c01_1 + 4)),
                      kind="hmma", wait="3", y=Y_HMMA, minst=HSI))
        seq.append(it(f"HMMA.16816.F32 R{c01_0}, R{MMA_A0}, R{MMA_B1}, R{c01_0}",
                      dsts=tuple(range(c01_0, c01_0 + 4)), srcs=tuple(range(c01_0, c01_0 + 4)),
                      kind="hmma", y=Y_HMMA, minst=HSI))
        if k < KS - 1:
            seq.append(it(f"LDS.128 R{MMA_A0}, [R4+{a_slot + (k + 1) * A_K_STRIDE:#x}]",
                          kind="mem", wb="0", minst=2))
        seq.append(it(f"HMMA.16816.F32 R{c11_1}, R{MMA_A1}, R{MMA_B1 + 2}, R{c11_1}",
                      dsts=tuple(range(c11_1, c11_1 + 4)), srcs=tuple(range(c11_1, c11_1 + 4)),
                      kind="hmma", y=Y_HMMA, minst=HSI))
        last_hmma = (k == KS - 1)
        seq.append(it(f"HMMA.16816.F32 R{c11_0}, R{MMA_A1}, R{MMA_B1}, R{c11_0}",
                      dsts=tuple(range(c11_0, c11_0 + 4)), srcs=tuple(range(c11_0, c11_0 + 4)),
                      kind="hmma", y=(Y_HMMA and not last_hmma), minst=(14 if last_hmma else HSI)))
        if k < KS - 1:
            seq.append(it(f"LDS.128 R{MMA_A1}, [R4+{a_slot + (k + 1) * A_K_STRIDE + 512:#x}]",
                          kind="mem", wb="1", minst=2))
            seq.append(it(f"LDS.128 R{MMA_B1}, [R5+{b_slot + (k + 1) * B_K_STRIDE + 512:#x}]",
                          kind="mem", wb="3", minst=2))
    emit_block(seq)


# ---------------- DECODE + A-LOAD role (warps 8..15) ----------------
DEC_BANKS = ((27, 1, 2, 3)[:KS], (44, 45, 46, 47)[:KS])
DEC_BANK_BAR = ("2", "3")
DEC_A = (11, 25)
DEC_SHFL_BAR = ("4", "5")
DEC_F1, DEC_F2 = 8, 9
DEC_W = (16, 17, 18, 19)
DEC_V = (5, 7, 30, 31)
DEC_HD = (20, 36)
DEC_GB = 12
DEC_ABASE = 14
DEC_ADVA = 26
DEC_ADVB = 34
DEC_ASM = 40
DEC_SH = 24
DEC_S2, DEC_S2P = 28, 29
DEC_ONES, DEC_BIAS, DEC_KINV, DEC_KBIAS = 6, 33, 32, 35


def emit_ldg_bank(bank_idx: int, advance_gb: bool = False, pred: str = ""):
    seq = []
    regs = DEC_BANKS[bank_idx]
    wb = DEC_BANK_BAR[bank_idx]
    p = f"{pred} " if pred else ""
    if advance_gb:
        seq.append(it(f"{p}IMAD.WIDE.U32 R{DEC_GB}, R{DEC_ADVB}, 0x1, R{DEC_GB}",
                      dsts=(DEC_GB, DEC_GB + 1), srcs=(DEC_GB, DEC_GB + 1, DEC_ADVB), minst=6))
    ldg_op = f"LDG.E.{LDG_MOD}" if LDG_MOD else "LDG.E"
    for k in range(KS):
        off = k * SLICE_BYTES
        assert off < (1 << 23)
        seq.append(it(f"{p}{ldg_op} R{regs[k]}, desc[UR4][R{DEC_GB}.64+{off:#x}]",
                      kind="mem", wb=wb, minst=1))
    return seq


def emit_decode_aload_round(slot: int, cur_bank: int, prefetch_next: bool, prefetch_pred: str = ""):
    seq = []
    b_slot = slot * B_SLOT_STRIDE
    a_slot = slot * A_SLOT_STRIDE
    regs = DEC_BANKS[cur_bank]
    b_wait = DEC_BANK_BAR[cur_bank]
    ldgs_op = "LDGSTS.E.BYPASS.LTC128B.128" if ALOAD_LTC else "LDGSTS.E.BYPASS.128"

    seq.append(it(f"SHFL.IDX PT, R{DEC_A[0]}, R{regs[0]}, R{DEC_SH}, 0x1f",
                  kind="mem", wait=b_wait, wb=DEC_SHFL_BAR[0], minst=2))

    if SYM_ALOAD:
        n_aload = KS // 2
        for j in range(n_aload):
            seq.append(it(f"{ldgs_op} [R{DEC_ASM}+{a_slot + j * A_K_STRIDE:#x}], "
                          f"desc[UR4][R{DEC_ABASE}.64+{j * 512:#x}]",
                          kind="mem", wb="0", minst=1))
    else:
        for k in range(KS):
            seq.append(it(f"@P1 {ldgs_op} [R{DEC_ASM}+{a_slot + k * A_K_STRIDE:#x}], "
                          f"desc[UR4][R{DEC_ABASE}.64+{k * 512:#x}]",
                          kind="mem", wb="0", minst=1))

    if prefetch_next:
        seq += emit_ldg_bank(1 - cur_bank, advance_gb=True, pred=prefetch_pred)

    for k in range(KS):
        b = regs[k]
        a_reg = DEC_A[k & 1]
        s_bar = DEC_SHFL_BAR[k & 1]
        hd = DEC_HD[k & 1]
        w0, w1, w2, w3 = DEC_W
        v0, v1, v2, v3 = DEC_V
        pr_wait = "1" if k >= 2 else ""

        if BITS == 3:
            seq.append(it(f"SHF.R.U64 R{DEC_F1}, R{b}, R{DEC_S2}, R{a_reg}", dsts=(DEC_F1,),
                          srcs=(b, DEC_S2), kind="int8", wait=s_bar))
            seq.append(it(f"SHF.R.U64 R{DEC_F2}, R{b}, R{DEC_S2P}, R{a_reg}", dsts=(DEC_F2,),
                          srcs=(b, DEC_S2P), kind="int8"))
            if k + 1 < KS:
                seq.append(it(f"SHFL.IDX PT, R{DEC_A[(k + 1) & 1]}, R{regs[k + 1]}, R{DEC_SH}, 0x1f",
                              kind="mem", wb=DEC_SHFL_BAR[(k + 1) & 1], minst=2))
            ew0 = [
                it(f"SGXT.U32 R{w0}, R{DEC_F1}, 0x10", dsts=(w0,), srcs=(DEC_F1,)),
                it(f"SHF.R.U32.HI R{w1}, RZ, 0x3, R{DEC_F1}", dsts=(w1,), srcs=(DEC_F1,), kind="shf"),
                it(f"SHF.R.U32.HI R{w2}, RZ, 0x6, R{DEC_F1}", dsts=(w2,), srcs=(DEC_F1,), kind="shf"),
                it(f"SHF.R.U32.HI R{w3}, RZ, 0x9, R{DEC_F1}", dsts=(w3,), srcs=(DEC_F1,), kind="shf"),
                it(f"SGXT.U32 R{w1}, R{w1}, 0x10", dsts=(w1,), srcs=(w1,)),
                it(f"SGXT.U32 R{w2}, R{w2}, 0x10", dsts=(w2,), srcs=(w2,)),
                it(f"SGXT.U32 R{w3}, R{w3}, 0x10", dsts=(w3,), srcs=(w3,)),
            ]
            ew1 = [
                it(f"SGXT.U32 R{v0}, R{DEC_F2}, 0x10", dsts=(v0,), srcs=(DEC_F2,)),
                it(f"SHF.R.U32.HI R{v1}, RZ, 0x3, R{DEC_F2}", dsts=(v1,), srcs=(DEC_F2,), kind="shf"),
                it(f"SHF.R.U32.HI R{v2}, RZ, 0x6, R{DEC_F2}", dsts=(v2,), srcs=(DEC_F2,), kind="shf"),
                it(f"SHF.R.U32.HI R{v3}, RZ, 0x9, R{DEC_F2}", dsts=(v3,), srcs=(DEC_F2,), kind="shf"),
                it(f"SGXT.U32 R{v1}, R{v1}, 0x10", dsts=(v1,), srcs=(v1,)),
                it(f"SGXT.U32 R{v2}, R{v2}, 0x10", dsts=(v2,), srcs=(v2,)),
                it(f"SGXT.U32 R{v3}, R{v3}, 0x10", dsts=(v3,), srcs=(v3,)),
            ]
            im0 = [it(f"IMAD R{r}, R{r}, {MUL1:#x}, RZ", dsts=(r,), srcs=(r,)) for r in DEC_W]
            id0 = [it(f"IDP.4A.U8.U8 R{r}, R{r}, R{DEC_ONES}, R{DEC_BIAS}", dsts=(r,), srcs=(r, DEC_ONES, DEC_BIAS)) for r in DEC_W]
            im1 = [it(f"IMAD R{r}, R{r}, {MUL1:#x}, RZ", dsts=(r,), srcs=(r,)) for r in DEC_V]
            id1 = [it(f"IDP.4A.U8.U8 R{r}, R{r}, R{DEC_ONES}, R{DEC_BIAS}", dsts=(r,), srcs=(r, DEC_ONES, DEC_BIAS)) for r in DEC_V]
            pr0 = [it(f"PRMT R{hd+3}, R{w1}, 0x5410, R{w0}", dsts=(hd+3,), srcs=(w1, w0), wait=pr_wait),
                   it(f"PRMT R{hd+2}, R{w3}, 0x5410, R{w2}", dsts=(hd+2,), srcs=(w3, w2))]
            hf0 = [it(f"HFMA2 R{hd+3}, R{hd+3}, R{DEC_KINV}, R{DEC_KBIAS}", dsts=(hd+3,), srcs=(hd+3, DEC_KINV, DEC_KBIAS), kind="hadd"),
                   it(f"HFMA2 R{hd+2}, R{hd+2}, R{DEC_KINV}, R{DEC_KBIAS}", dsts=(hd+2,), srcs=(hd+2, DEC_KINV, DEC_KBIAS), kind="hadd")]
            pr1 = [it(f"PRMT R{hd+1}, R{v1}, 0x5410, R{v0}", dsts=(hd+1,), srcs=(v1, v0)),
                   it(f"PRMT R{hd}, R{v3}, 0x5410, R{v2}", dsts=(hd,), srcs=(v3, v2))]
            hf1 = [it(f"HFMA2 R{hd+1}, R{hd+1}, R{DEC_KINV}, R{DEC_KBIAS}", dsts=(hd+1,), srcs=(hd+1, DEC_KINV, DEC_KBIAS), kind="hadd"),
                   it(f"HFMA2 R{hd}, R{hd}, R{DEC_KINV}, R{DEC_KBIAS}", dsts=(hd,), srcs=(hd, DEC_KINV, DEC_KBIAS), kind="hadd")]
            seq += [
                ew0[0], ew0[1], ew0[2], ew0[3],
                ew0[4], im0[0],
                ew0[5], im0[1],
                ew0[6], im0[2],
                ew1[0], im0[3],
                ew1[1], id0[0],
                ew1[2], id0[1],
                ew1[3], id0[2],
                ew1[4], id0[3],
                pr0[0], im1[0],
                pr0[1], im1[1],
                ew1[5], hf0[0],
                ew1[6], hf0[1],
                im1[2], im1[3],
                id1[0], id1[1], id1[2], id1[3],
                pr1[0], pr1[1],
                hf1[0], hf1[1],
            ]
        else:
            V4 = (DEC_F1, v1, v2, v3)
            seq += [
                it(f"SGXT.U32 R{w0}, R{b}, 0x10", dsts=(w0,), srcs=(b,)),
                it(f"SHF.R.U32.HI R{w1}, RZ, 0x4, R{b}", dsts=(w1,), srcs=(b,), kind="shf"),
                it(f"SHF.R.U32.HI R{w2}, RZ, 0x8, R{b}", dsts=(w2,), srcs=(b,), kind="shf"),
                it(f"SHF.R.U32.HI R{w3}, RZ, 0xc, R{b}", dsts=(w3,), srcs=(b,), kind="shf"),
                it(f"SHF.R.U32.HI R{DEC_F1}, RZ, 0x10, R{b}", dsts=(DEC_F1,), srcs=(b,), kind="shf"),
                it(f"SHF.R.U64 R{DEC_F2}, R{b}, R{DEC_S2P}, R{a_reg}", dsts=(DEC_F2,),
                   srcs=(b, DEC_S2P), kind="int8", wait=s_bar),
            ]
            if k + 1 < KS:
                seq.append(it(f"SHFL.IDX PT, R{DEC_A[(k + 1) & 1]}, R{regs[k + 1]}, R{DEC_SH}, 0x1f",
                              kind="mem", wb=DEC_SHFL_BAR[(k + 1) & 1], minst=2))
            e0 = [it(f"SGXT.U32 R{w1}, R{w1}, 0x10", dsts=(w1,), srcs=(w1,)),
                  it(f"SGXT.U32 R{w2}, R{w2}, 0x10", dsts=(w2,), srcs=(w2,)),
                  it(f"SGXT.U32 R{w3}, R{w3}, 0x10", dsts=(w3,), srcs=(w3,))]
            e1 = [it(f"SGXT.U32 R{v1}, R{DEC_F2}, 0x10", dsts=(v1,), srcs=(DEC_F2,)),
                  it(f"SHF.R.U32.HI R{v2}, RZ, 0x4, R{DEC_F2}", dsts=(v2,), srcs=(DEC_F2,), kind="shf"),
                  it(f"SHF.R.U32.HI R{v3}, RZ, 0x8, R{DEC_F2}", dsts=(v3,), srcs=(DEC_F2,), kind="shf"),
                  it(f"SGXT.U32 R{v2}, R{v2}, 0x10", dsts=(v2,), srcs=(v2,)),
                  it(f"SGXT.U32 R{v3}, R{v3}, 0x10", dsts=(v3,), srcs=(v3,))]
            im0 = [it(f"IMAD R{r}, R{r}, {MUL1:#x}, RZ", dsts=(r,), srcs=(r,)) for r in DEC_W]
            id0 = [it(f"IDP.4A.U8.U8 R{r}, R{r}, R{DEC_ONES}, R{DEC_BIAS}", dsts=(r,), srcs=(r, DEC_ONES, DEC_BIAS)) for r in DEC_W]
            im1 = [it(f"IMAD R{r}, R{r}, {MUL1:#x}, RZ", dsts=(r,), srcs=(r,)) for r in V4]
            id1 = [it(f"IDP.4A.U8.U8 R{r}, R{r}, R{DEC_ONES}, R{DEC_BIAS}", dsts=(r,), srcs=(r, DEC_ONES, DEC_BIAS)) for r in V4]
            pr0 = [it(f"PRMT R{hd+3}, R{w1}, 0x5410, R{w0}", dsts=(hd+3,), srcs=(w1, w0), wait=pr_wait),
                   it(f"PRMT R{hd+2}, R{w3}, 0x5410, R{w2}", dsts=(hd+2,), srcs=(w3, w2))]
            hf0 = [it(f"HFMA2 R{hd+3}, R{hd+3}, R{DEC_KINV}, R{DEC_KBIAS}", dsts=(hd+3,), srcs=(hd+3, DEC_KINV, DEC_KBIAS), kind="hadd"),
                   it(f"HFMA2 R{hd+2}, R{hd+2}, R{DEC_KINV}, R{DEC_KBIAS}", dsts=(hd+2,), srcs=(hd+2, DEC_KINV, DEC_KBIAS), kind="hadd")]
            pr1 = [it(f"PRMT R{hd+1}, R{v1}, 0x5410, R{DEC_F1}", dsts=(hd+1,), srcs=(v1, DEC_F1)),
                   it(f"PRMT R{hd}, R{v3}, 0x5410, R{v2}", dsts=(hd,), srcs=(v3, v2))]
            hf1 = [it(f"HFMA2 R{hd+1}, R{hd+1}, R{DEC_KINV}, R{DEC_KBIAS}", dsts=(hd+1,), srcs=(hd+1, DEC_KINV, DEC_KBIAS), kind="hadd"),
                   it(f"HFMA2 R{hd}, R{hd}, R{DEC_KINV}, R{DEC_KBIAS}", dsts=(hd,), srcs=(hd, DEC_KINV, DEC_KBIAS), kind="hadd")]
            seq += [
                e0[0], im0[0],
                e0[1], im1[0],
                e0[2], im0[1],
                e1[0], im0[2],
                e1[1], im0[3],
                e1[2], id0[0],
                e1[3], id0[1],
                e1[4], id0[2],
                pr0[0], id0[3],
                im1[1],
                pr0[1], hf0[0],
                im1[2], hf0[1],
                im1[3],
                id1[0], id1[1], id1[2], id1[3],
                pr1[0], pr1[1],
                hf1[0], hf1[1],
            ]

        seq.append(it(f"STS.128 [R4+{b_slot + k * B_K_STRIDE:#x}], R{hd}",
                      srcs=(hd, hd + 1, hd + 2, hd + 3), kind="mem", rb="1", minst=2))

    apred = "" if SYM_ALOAD else "@P1 "
    if IMAD_EARLY:
        seq.append(it(f"{apred}IMAD.WIDE.U32 R{DEC_ABASE}, R{DEC_ADVA}, 0x1, R{DEC_ABASE}",
                      dsts=(DEC_ABASE, DEC_ABASE + 1), srcs=(DEC_ABASE, DEC_ABASE + 1, DEC_ADVA), minst=2))
        seq.append(it("MOV R0, RZ", dsts=(0,), wait="0", minst=2))
    else:
        seq.append(it("MOV R0, RZ", dsts=(0,), wait="01", minst=2))
        seq.append(it(f"{apred}IMAD.WIDE.U32 R{DEC_ABASE}, R{DEC_ADVA}, 0x1, R{DEC_ABASE}",
                      dsts=(DEC_ABASE, DEC_ABASE + 1), srcs=(DEC_ABASE, DEC_ABASE + 1, DEC_ADVA), minst=6))
    emit_block(seq)


# ================= EMISSION =================
E(f"// {ENTRY} — x4c-ws8-v3-k31 (K={BITS}, dir={DIR}, K={KDIM}, N={NDIM}, GROUPS={GROUPS}, layout={LAYOUT}, KS={KS}, vec_epi={int(VEC_EPI)}, sym_aload={int(SYM_ALOAD)})")
E(f".entry {ENTRY}")
E("    .reg R0-R59")
E("    .regcount 64")
E("    .bar B0-B0")
E("    .param u64 d_tr")
E("    .param u64 d_a")
E("    .param u64 d_c")
E(f"    .shared .align 16 smem[{SMEM}]")
E()

I("LDCU.64 UR4, c[0x0][0x358]", wb=4, st=2)
I("S2R R7, SR_TID.X", wb=5, st=2)
I("S2R R0, SR_CTAID.X", wb=0, st=2)
I("SHF.R.U32.HI R5, RZ, 0x5, R7", wait="5", st=6)
I("LOP3.LUT R7, R7, 0x1f, RZ, 0xc0, !PT", st=6)
slot_group(0, 3, 9, wait="0")
I("ISETP.LT.AND P0, PT, R5, 0x8, PT", st=6)
if not SYM_ALOAD:
    I("ISETP.LT.AND P1, PT, R5, 0xc, PT", st=6)
I(f"MOV R10, {PAIRS:#x}", st=6)
I("LOP3.LUT R2, R5, 0x3, RZ, 0xc0, !PT", st=14)
I("@P0 BRA L_INIT_MMA", st=6)

# ---- Role DECODE (+ A-LOAD) init ----
I("IADD3 R1, PT, PT, R5, -0x8, RZ", st=6)
I("LDC.64 R12, c[0x0][0x380]", wb=1, st=8)
I("LDC.64 R14, c[0x0][0x388]", wb=3, st=2)
I("SHF.L.U32 R0, R3, 0x3, RZ", st=6)
I("IMAD.WIDE.U32 R12, R0, 0x1, R12", wait="1", st=6)
I("LDG.E.64 R12, desc[UR4][R12.64]", wait="4", wb=2, st=2)
I(f"IMAD R0, R3, {A_SLOT_B:#x}, RZ", st=6)
I(f"IMAD R0, R2, {A_SLAB_B:#x}, R0", st=6)
I("IMAD R0, R7, 0x10, R0", st=6)
if SYM_ALOAD:
    I("SHF.R.U32.HI R8, RZ, 0x2, R1", st=6)
    I(f"IMAD R0, R8, {(KS // 2) * 512:#x}, R0", st=6)
I("IMAD.WIDE.U32 R14, R0, 0x1, R14", wait="3", st=6)
I(f"IMAD R{DEC_ASM}, R2, 0x200, RZ", st=6)
I(f"IMAD R{DEC_ASM}, R7, 0x10, R{DEC_ASM}", st=6)
if SYM_ALOAD:
    I(f"IMAD R{DEC_ASM}, R8, {(KS // 2) * A_K_STRIDE:#x}, R{DEC_ASM}", st=6)
I(f"IADD3 R{DEC_ASM}, PT, PT, R{DEC_ASM}, {A_OFF:#x}, RZ", st=6)
I(f"MOV R{DEC_ADVA}, {KS * 512:#x}", st=2)
if BITS == 3:
    I("IMAD R0, R7, 0x18, RZ", st=6)
    I("IADD3 R0, PT, PT, R0, 0x318, RZ", st=6)
    I("IADD3 R11, PT, PT, R0, -0x1, RZ", st=6)
    I("SHF.R.U32.HI R11, RZ, 0x5, R11", st=6)
    I("IADD3 R8, PT, PT, R11, -0x18, RZ", st=6)
    I(f"IMAD R{DEC_S2}, R0, -0x1, RZ", st=6)
    I(f"LOP3.LUT R{DEC_S2}, R{DEC_S2}, 0x1f, RZ, 0xc0, !PT", st=6)
    I(f"IADD3 R{DEC_S2P}, PT, PT, R{DEC_S2}, 0xc, RZ", st=6)
    I("LOP3.LUT R0, R7, 0x3, RZ, 0xc0, !PT", st=6)
    I("IADD3 R0, PT, PT, R0, 0x1, RZ", st=6)
    I("SHF.R.U32.HI R0, RZ, 0x2, R0", st=6)
    I(f"IADD3 R{DEC_SH}, PT, PT, R7, 0x1f, RZ", st=6)
    I(f"IMAD R{DEC_SH}, R0, -0x1, R{DEC_SH}", st=6)
    I(f"LOP3.LUT R{DEC_SH}, R{DEC_SH}, 0x1f, RZ, 0xc0, !PT", st=6)
    I("IMAD R0, R9, 0x8, R1", st=6)
    I(f"IMAD R0, R0, {NT_STRIDE:#x}, R8", st=6)
else:
    I(f"IADD3 R{DEC_SH}, PT, PT, R7, 0x1f, RZ", st=6)
    I(f"LOP3.LUT R{DEC_SH}, R{DEC_SH}, 0x1f, RZ, 0xc0, !PT", st=6)
    I(f"MOV R{DEC_S2P}, {FSH:#x}", st=2)
    I("IMAD R0, R9, 0x8, R1", st=6)
    I(f"IMAD R0, R0, {NT_STRIDE:#x}, R7", st=6)
I("SHF.L.U32 R0, R0, 0x2, RZ", st=6)
I(f"IMAD.WIDE.U32 R{DEC_GB}, R0, 0x1, R{DEC_GB}", wait="2", st=6)
I("IMAD R4, R1, 0x200, RZ", st=6)
I("IMAD R4, R7, 0x10, R4", st=6)
I(f"MOV R{DEC_ADVB}, {ROUND_B_STEP:#x}", st=2)
I(f"MOV R{DEC_ONES}, 0x01010101", st=2)
I(f"MOV R{DEC_BIAS}, 0x6400", st=2)
I(f"MOV R{DEC_KINV}, 0x1eee1eee", st=2)
I(f"MOV R{DEC_KBIAS}, 0xc931c931", st=2)
emit_block(emit_ldg_bank(0, advance_gb=False))
emit_decode_aload_round(slot=0, cur_bank=0, prefetch_next=True)
I("BRA L_PRIME_BAR", st=6)

# ---- Role MMA init (warps 0..7): 32x32 ----
I("SHF.R.U32.HI R1, RZ, 0x2, R5", st=6, lbl="L_INIT_MMA")
I("IMAD R4, R1, 0x400, RZ", st=6)
I("IMAD R4, R7, 0x10, R4", st=6)
I(f"IADD3 R4, PT, PT, R4, {A_OFF:#x}, RZ", st=6)
I("IMAD R5, R2, 0x400, RZ", st=6)
I("IMAD R5, R7, 0x10, R5", st=6)
for r in range(MMA_ACC0, MMA_ACC0 + 32):
    I(f"MOV R{r}, RZ", st=1)
I("MOV R0, RZ", wait="4", st=2)

I("BAR.SYNC.DEFER_BLOCKING 0x0", y=True, st=6, lbl="L_PRIME_BAR")

I("ISETP.GT.AND P4, PT, R10, 0x1, PT", st=14, lbl="L_LOOP_TOP")
I("@P0 BRA L_EVEN_MMA", st=6)
emit_decode_aload_round(slot=1, cur_bank=1, prefetch_next=True, prefetch_pred="@P4")
I("BRA L_BAR_EVEN", st=6)

I("NOP", st=1, lbl="L_EVEN_MMA")
emit_mma_round_32x32(slot=0)

I("BAR.SYNC.DEFER_BLOCKING 0x0", y=True, st=6, lbl="L_BAR_EVEN")
I("IADD3 R10, PT, PT, R10, -0x1, RZ", st=6)
I("ISETP.GT.AND P3, PT, R10, RZ, PT", st=14)
I("@P0 BRA L_ODD_MMA", st=6)
I("@!P3 BRA L_BAR_ODD", st=6)
emit_decode_aload_round(slot=0, cur_bank=0, prefetch_next=True)
I("BRA L_BAR_ODD", st=6)

I("NOP", st=1, lbl="L_ODD_MMA")
emit_mma_round_32x32(slot=1)

I("BAR.SYNC.DEFER_BLOCKING 0x0", y=True, st=6, lbl="L_BAR_ODD")
I("@P3 BRA L_LOOP_TOP", st=6)

# ================= EPILOGUE =================
I("@!P0 BRA L_FOLD_BAR", st=6)
I("S2R R20, SR_TID.X", wb=1, st=2)
I("SHF.R.U32.HI R22, RZ, 0x5, R20", wait="1", st=6)
I("LOP3.LUT R23, R20, 0x1f, RZ, 0xc0, !PT", st=6)
I("LOP3.LUT R0, R22, 0x3, RZ, 0xc0, !PT", st=6)
I("SHF.R.U32.HI R1, RZ, 0x2, R22", st=6)
I("SHF.R.U32.HI R2, RZ, 0x2, R23", st=6)
I("LOP3.LUT R3, R23, 0x3, RZ, 0xc0, !PT", st=6)

if VEC_EPI:
    I(f"IMAD R6, R1, {32 * COLS * 2:#x}, RZ", st=6)
    I(f"IMAD R6, R2, {COLS * 2:#x}, R6", st=6)
    I("IMAD R6, R0, 0x40, R6", st=6)
    I("IMAD R6, R3, 0x4, R6", st=6)
    f2_seq = []
    for s_loc in range(2):
        for t_loc in range(2):
            for f in range(2):
                a = mma_acc(s_loc, t_loc, f)
                f2_seq.append(it(f"F2FP.F16.F32.PACK_AB R{a}, R{a+1}, R{a}",
                                 dsts=(a,), srcs=(a+1, a), kind="int"))
                f2_seq.append(it(f"F2FP.F16.F32.PACK_AB R{a+2}, R{a+3}, R{a+2}",
                                 dsts=(a+2,), srcs=(a+3, a+2), kind="int"))
    for s_loc in range(2):
        s_off = s_loc * 16 * COLS * 2
        for t_loc in range(2):
            for f in range(2):
                a = mma_acc(s_loc, t_loc, f)
                f2_seq.append(it(f"STS [R6+{s_off + (t_loc * 16 + f * 8) * 2:#x}], R{a}",
                                 srcs=(a,), kind="mem", rb="3", minst=2))
                f2_seq.append(it(f"STS [R6+{s_off + 8 * COLS * 2 + (t_loc * 16 + f * 8) * 2:#x}], R{a+2}",
                                 srcs=(a+2,), kind="mem", rb="3", minst=2))
    emit_block(f2_seq)
    I("MOV R0, RZ", wait="3", st=2)

    I("BAR.SYNC.DEFER_BLOCKING 0x0", y=True, st=6, lbl="L_FOLD_BAR")

    I("S2R R20, SR_TID.X", wb=1, st=2)
    I("S2R R21, SR_CTAID.X", wb=2, st=2)
    I("LDC.64 R16, c[0x0][0x390]", wb=5, st=2)
    I("SHF.L.U32 R23, R20, 0x4, RZ", wait="1", st=6)
    I("SHF.R.U32.HI R22, RZ, 0x4, R20", st=6)
    I("LOP3.LUT R15, R20, 0xf, RZ, 0xc0, !PT", st=6)
    I("LDS.128 R24, [R23]", wb=0, st=2)
    I("LDS.128 R28, [R23+0x2000]", wb=1, st=2)
    slot_group(21, 18, 19, wait="2")
    I(f"IMAD R0, R18, {M_OUT * NDIM * 2:#x}, RZ", st=6)
    I(f"IMAD R0, R22, {NDIM * 2:#x}, R0", st=6)
    I(f"IMAD R0, R19, {COLS * 2:#x}, R0", st=6)
    I("IMAD R0, R15, 0x10, R0", st=6)
    I("IMAD.WIDE.U32 R16, R0, 0x1, R16", wait="5", st=6)
    stg_op = "STG.E.EF.128" if STG_EF else "STG.E.128"
    I(f"{stg_op} desc[UR4][R16.64], R24", wait="0", rb=3, st=4)
    I(f"{stg_op} desc[UR4][R16.64+{32 * NDIM * 2:#x}], R28", wait="1", rb=3, st=4)
    I("MOV R0, RZ", wait="3", st=2)
else:
    I(f"IMAD R6, R1, {32 * COLS * 4:#x}, RZ", st=6)
    I(f"IMAD R6, R2, {COLS * 4:#x}, R6", st=6)
    I("IMAD R6, R0, 0x80, R6", st=6)
    I("IMAD R6, R3, 0x8, R6", st=6)
    for s_loc in range(2):
        s_off = s_loc * 16 * COLS * 4
        for t_loc in range(2):
            for f in range(2):
                I(f"STS.64 [R6+{s_off + (t_loc * 16 + f * 8) * 4:#x}], R{mma_acc(s_loc, t_loc, f)}", rb=3, st=4)
                I(f"STS.64 [R6+{s_off + 8 * COLS * 4 + (t_loc * 16 + f * 8) * 4:#x}], R{mma_acc(s_loc, t_loc, f) + 2}", rb=3, st=4)
    I("MOV R0, RZ", wait="3", st=2)

    I("BAR.SYNC.DEFER_BLOCKING 0x0", y=True, st=6, lbl="L_FOLD_BAR")

    I("S2R R20, SR_TID.X", wb=1, st=2)
    I("S2R R21, SR_CTAID.X", wb=2, st=2)
    I("LDC.64 R16, c[0x0][0x390]", wb=5, st=2)
    I("SHF.L.U32 R23, R20, 0x2, RZ", wait="1", st=6)
    I("SHF.R.U32.HI R22, RZ, 0x7, R20", st=6)
    I("LOP3.LUT R27, R20, 0x7f, RZ, 0xc0, !PT", st=6)
    slot_group(21, 18, 19, wait="2")
    I(f"IMAD R0, R18, {M_OUT * NDIM * 2:#x}, RZ", st=6)
    I(f"IMAD R0, R22, {NDIM * 2:#x}, R0", st=6)
    I(f"IMAD R0, R19, {COLS * 2:#x}, R0", st=6)
    I("IMAD R0, R27, 0x2, R0", st=6)
    I("IMAD.WIDE.U32 R16, R0, 0x1, R16", wait="5", st=6)
    for k in range(0, 16, 2):
        I(f"LDS R24, [R23+{k * 512 * 4:#x}]", wait=("" if k == 0 else "3"), wb=0, st=2)
        I(f"LDS R25, [R23+{(k + 1) * 512 * 4:#x}]", wb=1, st=2)
        I("F2F.F16.F32 R24, R24", wait="0", wb=4, st=2)
        I("F2F.F16.F32 R25, R25", wait="1", wb=5, st=6)
        I(f"STG.E.U16 desc[UR4][R16.64+{4 * k * NDIM * 2:#x}], R24", wait="4", rb=3, st=4)
        I(f"STG.E.U16 desc[UR4][R16.64+{4 * (k + 1) * NDIM * 2:#x}], R25", wait="5", rb=3, st=4)
    I("MOV R0, RZ", wait="3", st=2)

I("EXIT", st=5)
I("BRA 0x0", st=5)
E(".endentry")

instr = [s.strip() for s in L if s.strip() and not s.strip().startswith(("//", "."))]
for s in instr:
    m = re.match(r"(?:\w+:\s+)?\[[^]]*\]\s+(?:@!?P\d\s+)?(\w[\w.]*)\s+(?:PT,\s*)?R(\d+)", s)
    if m and m.group(1) not in ("EXIT", "BRA", "BAR.SYNC.DEFER_BLOCKING",
                                "STS", "STS.64", "STS.128", "STG.E.U16", "STG.E.128", "STG.E.EF.128",
                                "LDGSTS.E.BYPASS.128", "LDGSTS.E.BYPASS.LTC128B.128"):
        assert int(m.group(2)) < 60, f"write to R>=60: {s}"

path = sys.argv[1] if len(sys.argv) > 1 else f"/opt/moet/diagnostics/r12_levers/l3_plan_m3_pipeline/cubins/{ENTRY}.sass"
os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
with open(path, "w") as f:
    f.write("\n".join(L) + "\n")
print(
    f"wrote {path} ({len(instr)} instr, x4c-ws8-v3-k31 K={BITS} dir={DIR} K={KDIM} N={NDIM} "
    f"GROUPS={GROUPS} magic={'7' if GMAGIC7 else ('3' if GMAGIC3 else 'pow2')} "
    f"layout={LAYOUT} NT_STRIDE={NT_STRIDE} SLICE_BYTES={SLICE_BYTES} smem={SMEM})"
)
