#!/usr/bin/env python3
"""t3_quadrant_sm120 — SM120 Quadrant / Sub-Partition Interference Probe (Experiment T3 of the
cubit / blackwellsmatter.com occupancy-aware scheduler study, specialized for GLM-5.3 EXL3).

Measures per-warp SR_CLOCKLO cycles on RTX PRO 6000 Blackwell (sm_120) when:
  - Role A (HMMA warps): continuous HMMA.16816.F32.F16 on independent accumulator quads
  - Role B (EXL3-ALU warps): real K=3 EXL3 MUL1 decode stream
      (2x SHF.R.U64 + 6x SHF.R.U32.HI + 8x SGXT.U32 + 8x IMAD + 8x IDP.4A.U8.U8 + 4x PRMT + 4x HFMA2)
    tested in BOTH original separated order AND T2.1 X/Y-interleaved order!

Warp masks (32-bit u32 parameters: mask_a, mask_b) allow ONE cubin to measure EVERY placement
and occupancy shape cleanly with per-warp timers:
  - Solo A (mask_a=0x1, mask_b=0x0) & Solo B (mask_a=0x0, mask_b=0x1)
  - (0, 1): different quadrants (0 mod 4 != 1 mod 4)  [mask_a=0x1, mask_b=0x2]
  - (0, 2), (0, 3): other different-quadrant controls
  - (0, 4): SAME quadrant (0 mod 4 == 4 mod 4)        [mask_a=0x1, mask_b=0x10]
  - 4+4: warps 0..3 HMMA + warps 4..7 EXL3            [0x000f, 0x00f0]
  - 8+4: warps 0..7 HMMA + warps 8..11 EXL3           [0x00ff, 0x0f00]  <- x4c-ws design point!
  - 12+4: warps 0..11 HMMA + warps 12..15 EXL3        [0x0fff, 0xf000]
  - 8+8: warps 0..7 HMMA + warps 8..15 EXL3           [0x00ff, 0xff00]

Also tests yield-flag variants: Y=- (default) vs Y=Y on Role A (HMMA) and Role B (EXL3-ALU).
All loops synchronized at start via BAR.SYNC.DEFER_BLOCKING (every warp arrives before role branch!)
so both roles enter their timed window simultaneously!
"""
import json
import os
import subprocess
import sys

CUBIT_ROOT = os.environ.get("CUBIT_ROOT", "cubit")
CUBIT = f"{CUBIT_ROOT}/target/release/cubit"


def cc(wait="", rb="-", wb="-", y=False, st=6):
    m = "".join(str(b) if str(b) in wait else "-" for b in range(6))
    return f"[B{m}:R{rb}:W{wb}:{'Y' if y else '-'}:S{st:02d}]"


def emit_t3_kernel(name: str, alu_order: str, y_hmma: bool, y_alu: bool,
                   hmma_reps: int = 32, alu_tiles: int = 16) -> str:
    """Emit a self-contained SM120 SASS kernel with parameters:
       u64 out      (0x380)  u32[32] per-warp elapsed clock cycles
       u32 mask_a   (0x388)  bitmask of warps running Role A (HMMA)
       u32 mask_b   (0x38c)  bitmask of warps running Role B (EXL3-ALU)
       u32 iters_a  (0x390)  outer loop count for Role A (each iter = hmma_reps HMMAs)
       u32 iters_b  (0x394)  outer loop count for Role B (each iter = alu_tiles * 40 ops)
    """
    L = []
    def E(s=""): L.append(s)
    def I(txt, wait="", rb="-", wb="-", y=False, st=6, lbl=None):
        pref = f"{lbl}:  " if lbl else "    "
        L.append(f"{pref}{cc(wait, rb, wb, y, st)} {txt} ;")

    E(f"// {name}: T3 SM120 quadrant probe (alu_order={alu_order}, y_hmma={y_hmma}, y_alu={y_alu})")
    E(f".entry {name}")
    E("    .reg R0-R59")
    E("    .regcount 64")
    E("    .bar B0-B0")
    E("    .param u64 out")
    E("    .param u32 mask_a")
    E("    .param u32 mask_b")
    E("    .param u32 iters_a")
    E("    .param u32 iters_b")
    E()
    # Prologue
    I("LDCU.64 UR4, c[0x0][0x358]", wb=0, st=2)
    I("S2R R0, SR_TID.X", wb=1, st=2)
    I("LDC.64 R2, c[0x0][0x380]", wb=2, st=8)   # out
    I("LDC R4, c[0x0][0x388]", wb=3, st=8)      # mask_a
    I("LDC R5, c[0x0][0x38c]", wb=4, st=8)      # mask_b
    I("LDC R6, c[0x0][0x390]", wb=5, st=8)      # iters_a
    I("LDC R7, c[0x0][0x394]", wb=5, st=2)      # iters_b (shares W5)
    I("SHF.R.U32.HI R8, RZ, 0x5, R0", wait="1", st=6)          # warp = tid >> 5
    I("LOP3.LUT R9, R0, 0x1f, RZ, 0xc0, !PT", st=6)            # lane = tid & 31
    I("MOV R10, 0x1", st=6)
    I("SHF.L.U32 R10, R10, R8, RZ", st=6)                      # bit = 1 << warp
    # Initialize data registers deterministically
    I("MOV R12, 0x01010101", st=2)    # ONES
    I("MOV R13, 0x6400", st=2)        # BIAS
    I("MOV R14, 0x1eee1eee", st=2)    # KINV
    I("MOV R15, 0xc931c931", st=2)    # KBIAS
    I("MOV R16, 0x8", st=2)           # S2
    I("MOV R17, 0x14", st=2)          # S2P
    I("IADD3 R18, PT, PT, R0, 0x1234, RZ", st=6)  # WB
    I("IADD3 R19, PT, PT, R0, 0x5678, RZ", st=6)  # WA
    for r in range(20, 56):
        I(f"MOV R{r}, R18", st=1)
    # Wait all prologue loads, check role masks
    I("LOP3.LUT R11, R4, R10, RZ, 0xc0, !PT", wait="02345", st=6)  # mask_a & bit
    I("ISETP.NE.AND P0, PT, R11, RZ, PT", st=6)                    # P0 = is Role A
    I("LOP3.LUT R11, R5, R10, RZ, 0xc0, !PT", st=6)                # mask_b & bit
    I("ISETP.NE.AND P1, PT, R11, RZ, PT", st=6)                    # P1 = is Role B
    I("ISETP.EQ.AND P2, PT, R9, RZ, PT", st=14)                    # P2 = lane 0 (guard floor >= 13)
    # Synchronize ALL warps of the CTA before anyone enters their timed loop!
    I("BAR.SYNC.DEFER_BLOCKING 0x0", y=True, st=6)
    I("@P0 BRA L_ROLE_A", st=6)
    I("@P1 BRA L_ROLE_B", st=6)
    I("EXIT", st=5)

    # -------- ROLE A: continuous HMMA.16816.F32.F16 --------
    # 4 independent accumulator quads: R32..35, R36..39, R40..43, R44..47
    # A frag: R24..27, B frags: R20..21 and R22..23 (never overwritten!)
    I("CS2R R56, SR_CLOCKLO", st=15, lbl="L_ROLE_A")
    I("ISETP.GT.AND P3, PT, R6, RZ, PT", st=14)
    I("@!P3 BRA L_END_A", st=6)
    E("L_LOOP_A:")
    accs = (32, 36, 40, 44)
    for k in range(hmma_reps):
        c = accs[k % 4]
        breg = 20 if (k % 2 == 0) else 22
        I(f"HMMA.16816.F32 R{c}, R24, R{breg}, R{c}", y=y_hmma, st=6)
    I("IADD3 R6, PT, PT, R6, -0x1, RZ", st=6)
    I("ISETP.GT.AND P3, PT, R6, RZ, PT", st=14)
    I("@P3 BRA L_LOOP_A", st=6)
    I("NOP", st=15, lbl="L_END_A")
    I("CS2R R58, SR_CLOCKLO", st=15)
    I("BRA L_STORE", st=6)

    # -------- ROLE B: real EXL3 MUL1 ALU stream (40 ops/tile) --------
    # Registers: WB=R18, WA=R19, S2=R16, S2P=R17, F1=R20, F2=R21,
    #            W=(R24,R25,R26,R27), V=(R28,R29,R30,R31), HD=(R32..R35)
    #            ONES=R12, BIAS=R13, KINV=R14, KBIAS=R15
    I("CS2R R56, SR_CLOCKLO", st=15, lbl="L_ROLE_B")
    I("ISETP.GT.AND P3, PT, R7, RZ, PT", st=14)
    I("@!P3 BRA L_END_B", st=6)
    E("L_LOOP_B:")
    MUL1 = 0x83DCD12D
    W = (24, 25, 26, 27)
    V = (28, 29, 30, 31)
    for _ in range(alu_tiles):
        if alu_order == "sep":
            # Production separated order (exactly gen_exl3_wave_k3g.py!)
            I("SHF.R.U64 R20, R18, R16, R19", y=y_alu, st=2)
            I("SHF.R.U64 R21, R18, R17, R19", y=y_alu, st=6)
            for f, hd in ((20, 34), (21, 32)):
                I(f"SHF.R.U32.HI R{W[1]}, RZ, 0x3, R{f}", y=y_alu, st=1)
                I(f"SHF.R.U32.HI R{W[2]}, RZ, 0x6, R{f}", y=y_alu, st=1)
                I(f"SHF.R.U32.HI R{W[3]}, RZ, 0x9, R{f}", y=y_alu, st=1)
                I(f"SGXT.U32 R{W[0]}, R{f}, 0x10", y=y_alu, st=3)
                I(f"SGXT.U32 R{W[1]}, R{W[1]}, 0x10", y=y_alu, st=1)
                I(f"SGXT.U32 R{W[2]}, R{W[2]}, 0x10", y=y_alu, st=1)
                I(f"SGXT.U32 R{W[3]}, R{W[3]}, 0x10", y=y_alu, st=3)
                for idx, r in enumerate(W):
                    I(f"IMAD R{r}, R{r}, {MUL1:#x}, RZ", y=y_alu, st=(3 if idx == 3 else 1))
                for idx, r in enumerate(W):
                    I(f"IDP.4A.U8.U8 R{r}, R{r}, R12, R13", y=y_alu, st=(4 if idx == 3 else 1))
                I(f"PRMT R{hd+1}, R{W[1]}, 0x5410, R{W[0]}", y=y_alu, st=2)
                I(f"PRMT R{hd}, R{W[3]}, 0x5410, R{W[2]}", y=y_alu, st=4)
                I(f"HFMA2 R{hd+1}, R{hd+1}, R14, R15", y=y_alu, st=2)
                I(f"HFMA2 R{hd}, R{hd}, R14, R15", y=y_alu, st=1)
        else:
            # T2.1 X/Y-interleaved order (1:1 X and Y alternation!)
            I("SHF.R.U64 R20, R18, R16, R19", y=y_alu, st=2)
            I("SHF.R.U64 R21, R18, R17, R19", y=y_alu, st=6)
            I(f"SGXT.U32 R{W[0]}, R20, 0x10", y=y_alu, st=1)
            I(f"SHF.R.U32.HI R{W[1]}, RZ, 0x3, R20", y=y_alu, st=1)
            I(f"SHF.R.U32.HI R{W[2]}, RZ, 0x6, R20", y=y_alu, st=1)
            I(f"SHF.R.U32.HI R{W[3]}, RZ, 0x9, R20", y=y_alu, st=3)
            # 1:1 X/Y zip!
            zip_ops = [
                (f"SGXT.U32 R{W[1]}, R{W[1]}, 0x10", f"IMAD R{W[0]}, R{W[0]}, {MUL1:#x}, RZ"),
                (f"SGXT.U32 R{W[2]}, R{W[2]}, 0x10", f"IMAD R{W[1]}, R{W[1]}, {MUL1:#x}, RZ"),
                (f"SGXT.U32 R{W[3]}, R{W[3]}, 0x10", f"IMAD R{W[2]}, R{W[2]}, {MUL1:#x}, RZ"),
                (f"SGXT.U32 R{V[0]}, R21, 0x10",     f"IMAD R{W[3]}, R{W[3]}, {MUL1:#x}, RZ"),
                (f"SHF.R.U32.HI R{V[1]}, RZ, 0x3, R21", f"IDP.4A.U8.U8 R{W[0]}, R{W[0]}, R12, R13"),
                (f"SHF.R.U32.HI R{V[2]}, RZ, 0x6, R21", f"IDP.4A.U8.U8 R{W[1]}, R{W[1]}, R12, R13"),
                (f"SHF.R.U32.HI R{V[3]}, RZ, 0x9, R21", f"IDP.4A.U8.U8 R{W[2]}, R{W[2]}, R12, R13"),
                (f"SGXT.U32 R{V[1]}, R{V[1]}, 0x10", f"IDP.4A.U8.U8 R{W[3]}, R{W[3]}, R12, R13"),
                (f"PRMT R35, R{W[1]}, 0x5410, R{W[0]}", f"IMAD R{V[0]}, R{V[0]}, {MUL1:#x}, RZ"),
                (f"PRMT R34, R{W[3]}, 0x5410, R{W[2]}", f"IMAD R{V[1]}, R{V[1]}, {MUL1:#x}, RZ"),
                (f"SGXT.U32 R{V[2]}, R{V[2]}, 0x10", "HFMA2 R35, R35, R14, R15"),
                (f"SGXT.U32 R{V[3]}, R{V[3]}, 0x10", "HFMA2 R34, R34, R14, R15"),
            ]
            for ox, oy in zip_ops:
                I(ox, y=y_alu, st=2)
                I(oy, y=y_alu, st=2)
            # Finish wave 1
            I(f"IMAD R{V[2]}, R{V[2]}, {MUL1:#x}, RZ", y=y_alu, st=2)
            I(f"IMAD R{V[3]}, R{V[3]}, {MUL1:#x}, RZ", y=y_alu, st=2)
            for idx, r in enumerate(V):
                I(f"IDP.4A.U8.U8 R{r}, R{r}, R12, R13", y=y_alu, st=(4 if idx == 3 else 1))
            I(f"PRMT R33, R{V[1]}, 0x5410, R{V[0]}", y=y_alu, st=2)
            I(f"PRMT R32, R{V[3]}, 0x5410, R{V[2]}", y=y_alu, st=4)
            I("HFMA2 R33, R33, R14, R15", y=y_alu, st=2)
            I("HFMA2 R32, R32, R14, R15", y=y_alu, st=1)
    I("IADD3 R7, PT, PT, R7, -0x1, RZ", st=6)
    I("ISETP.GT.AND P3, PT, R7, RZ, PT", st=14)
    I("@P3 BRA L_LOOP_B", st=6)
    I("NOP", st=15, lbl="L_END_B")
    I("CS2R R58, SR_CLOCKLO", st=15)

    # -------- STORE per-warp elapsed clock cycles (lane 0 writes out[warp]) --------
    I("IADD3 R56, PT, PT, R58, -R56, RZ", st=6, lbl="L_STORE")
    I("SHF.L.U32 R10, R8, 0x2, RZ", st=6)
    I("IMAD.WIDE.U32 R2, R10, 0x1, R2", st=6)
    I("@P2 STG.E desc[UR4][R2.64], R56", rb=0, st=2)
    I("MOV R10, RZ", wait="0", st=2)
    I("EXIT", st=5)
    I("BRA 0x0", st=5)
    E(".endentry")
    return "\n".join(L) + "\n"


def main():
    outdir = sys.argv[1] if len(sys.argv) > 1 else "/tmp/t3_quadrant"
    os.makedirs(outdir, exist_ok=True)
    env = os.environ.copy()
    env.update({"CUBIT_VERIFY": "1", "CUBIT_VERIFY_FLOW": "1"})
    specs = [
        ("t3_hmma_exl3_sep",      "sep", False, False),
        ("t3_hmma_exl3_xy",       "xy",  False, False),
        ("t3_hmma_exl3_xy_yhmma", "xy",  True,  False),
        ("t3_hmma_exl3_xy_yboth", "xy",  True,  True),
    ]
    manifest = []
    for name, order, yh, ya in specs:
        sass = emit_t3_kernel(name, order, yh, ya)
        sp = f"{outdir}/{name}.sass"
        cp = f"{outdir}/{name}.cubin"
        open(sp, "w").write(sass)
        r = subprocess.run([CUBIT, "asm", sp, "-o", cp], cwd=CUBIT_ROOT, env=env, capture_output=True, text=True)
        assert r.returncode == 0, f"cubit failed {name}:\n{r.stderr}\n{r.stdout}"
        assert "0 unprotected RAW, 0 broken WAR" in r.stderr, r.stderr
        assert "0 source register(s)" in r.stderr and "0 branch(es)" in r.stderr, r.stderr
        manifest.append({"name": name, "alu_order": order, "y_hmma": yh, "y_alu": ya, "cubin": cp})
        print(f"OK {name}: {cp}")
    open(f"{outdir}/manifest.json", "w").write(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
