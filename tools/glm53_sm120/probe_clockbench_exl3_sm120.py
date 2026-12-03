#!/usr/bin/env python3
"""clockbench_exl3_ops — SM120 clock-bench probes for the 4 EXL3 MUL1 ALU ops not yet in
barracuda/data_clockbench_sm120_20261110.py:
  SGXT.U32, PRMT, IDP.4A.U8.U8, HFMA2
Generates solo throughput probes + mixed-stream probes against Group X (IADD3) and Group Y (IMAD)
to verify H1 (SGXT/PRMT in X; IDP/HFMA2 in Y) on RTX PRO 6000 silicon in ~2 s during the next GPU window.
Assembles and verifies every probe cubin on CPU with cubit 9cc7334 right now.
"""
import json
import os
import subprocess
import sys

if os.environ.get("BARRACUDA_ROOT"):
    sys.path.insert(0, os.environ["BARRACUDA_ROOT"])
from barracuda import Builder, ctrl

CUBIT_ROOT = os.environ.get("CUBIT_ROOT", "cubit")
CUBIT = f"{CUBIT_ROOT}/target/release/cubit"
SAFE = ctrl(stall=15)

OPS = {
    "iadd3": "IADD3 R{d}, PT, PT, R4, R5, RZ",
    "imad":  "IMAD R{d}, R4, R5, RZ",
    "sgxt":  "SGXT.U32 R{d}, R4, 0x10",
    "prmt":  "PRMT R{d}, R4, 0x5410, R5",
    "idp":   "IDP.4A.U8.U8 R{d}, R4, R6, R7",
    "hfma2": "HFMA2 R{d}, R4, R6, R7",
}

SOLO = ("sgxt", "prmt", "idp", "hfma2", "iadd3", "imad")
MIX = {
    "sgxt__iadd3":  ("sgxt", "iadd3"),
    "sgxt__imad":   ("sgxt", "imad"),
    "prmt__iadd3":  ("prmt", "iadd3"),
    "prmt__imad":   ("prmt", "imad"),
    "idp__iadd3":   ("idp", "iadd3"),
    "idp__imad":    ("idp", "imad"),
    "hfma2__iadd3": ("hfma2", "iadd3"),
    "hfma2__imad":  ("hfma2", "imad"),
    "sgxt__idp":    ("sgxt", "idp"),
    "prmt__hfma2":  ("prmt", "hfma2"),
}


def build_probe(name: str, seq: list[str], reps: int) -> str:
    b = Builder()
    b.kernel(name, reg="R0-R47", params=["ptr out", "u32 seed"], extra_directives=[".regcount 48"])
    for nm, phys in (("tid", "R0"), ("cta", "R1"), ("in0", "R4"), ("in1", "R5"),
                     ("c0", "R6"), ("c1", "R7"), ("dt", "R12"), ("id", "R13")):
        b.reg(nm, phys=phys)
    for nm, phys in (("outp", "R2"), ("t0", "R8"), ("t1", "R10")):
        b.reg(nm, phys=phys, n=2)
    b.block("prologue")
    b.i("LDCU.64 UR4, c[0x0][0x358]", ctrl=ctrl(stall=1, write_bar=0))
    b.i("S2R {tid}, SR_TID.X", ctrl=ctrl(stall=1, write_bar=1))
    b.i("S2R {cta}, SR_CTAID.X", ctrl=ctrl(stall=1, write_bar=2))
    b.i("LDC.64 {outp}, c[0x0][0x380]", ctrl=ctrl(stall=8, write_bar=3))
    b.i("LDC {in0}, c[0x0][0x388]", ctrl=ctrl(stall=2, write_bar=4))
    b.i("IMAD {id}, {cta}, 0x400, {tid}", ctrl=ctrl(stall=15, bars=(0, 1, 2, 3, 4)))
    b.i("IADD3 {in0}, PT, PT, {in0}, {id}, RZ", ctrl=SAFE)
    b.i("LOP3.LUT {in1}, {id}, 0x5bd1e995, RZ, 0x3c, !PT", ctrl=SAFE)
    b.i("MOV {c0}, 0x01010101", ctrl=SAFE)
    b.i("MOV {c1}, 0x6400", ctrl=SAFE)
    b.block("window")
    b.i("CS2R {t0}, SR_CLOCKLO", ctrl=SAFE)
    idx = 0
    for _ in range(reps):
        for op_key in seq:
            d = 16 + (idx % 16)
            idx += 1
            b.i(OPS[op_key].format(d=d), ctrl=ctrl(stall=1))
    b.i("NOP", ctrl=SAFE)
    b.i("CS2R {t1}, SR_CLOCKLO", ctrl=SAFE)
    b.block("epilogue")
    b.i("IADD3 {dt}, PT, PT, {t1}, -{t0}, RZ", ctrl=SAFE)
    b.i("SHF.L.U32 R14, {id}, 0x2, RZ", ctrl=SAFE)
    b.i("IMAD.WIDE.U32 {outp}, R14, 0x1, {outp}", ctrl=SAFE)
    b.i("STG.E desc[UR4][{outp}.64], {dt}", ctrl=ctrl(stall=2, read_bar=0))
    b.i("MOV R14, RZ", ctrl=ctrl(stall=2, bars=(0,)))
    b.i("EXIT", ctrl=ctrl(stall=5))
    b.i("BRA 0x0", ctrl=ctrl(stall=5))
    return b.emit()


def main():
    outdir = sys.argv[1] if len(sys.argv) > 1 else "/tmp/clockbench_exl3"
    os.makedirs(outdir, exist_ok=True)
    env = os.environ.copy()
    env.update({"CUBIT_VERIFY": "1", "CUBIT_VERIFY_FLOW": "1"})
    manifest = []
    specs = [(f"tp_{k}", [k], (64, 256)) for k in SOLO] + [(f"mix_{k}", list(v), (32, 96)) for k, v in MIX.items()]
    for base_name, seq, lengths in specs:
        for n in lengths:
            kname = f"{base_name}_n{n}"
            sass = build_probe(kname, seq, n)
            sp = f"{outdir}/{kname}.sass"
            cp = f"{outdir}/{kname}.cubin"
            open(sp, "w").write(sass)
            r = subprocess.run([CUBIT, "asm", sp, "-o", cp], cwd=CUBIT_ROOT, env=env, capture_output=True, text=True)
            assert r.returncode == 0, f"cubit failed {kname}:\n{r.stderr}\n{r.stdout}"
            assert "0 unprotected RAW, 0 broken WAR" in r.stderr, r.stderr
            manifest.append({"name": kname, "group": base_name, "ops": seq, "reps": n, "cubin": cp})
    open(f"{outdir}/manifest.json", "w").write(json.dumps(manifest, indent=2) + "\n")
    print(f"Built & verified {len(manifest)} SM120 EXL3 clockbench probe cubins in {outdir}")


if __name__ == "__main__":
    main()
