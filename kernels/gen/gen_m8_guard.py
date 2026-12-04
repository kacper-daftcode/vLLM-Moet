#!/usr/bin/env python3
"""F1 charteru CAPTURE-SAFE [E] 2026-08-10: injektor guardu pustej grupy
do kanonów m8 (uni/ucb2/k1/dn3) — NIE dotyka generatorów ani ciał
kanonów; wstawia SAMODOMKNIĘTY blok na wejściu kernela:

    expert = slot (k1/dn3, 6 slotów) | slot mod 6 (uni/ucb2, 12 slotów)
    LDG.E.128 x2 row_map[expert][0..7] (nowy 4. param d_rmap, (6,8) i32)
    AND-reduce 8 wartości; jeśli == 0xFFFFFFFF (8x -1) -> EXIT CTA

Blok używa wyłącznie rejestrów martwych na wejściu oryginalnego ciała
(R2, R20-21, R24-31, P0 — audyt write-first wbudowany) i domyka
wszystkie własne scoreboardy przed oddaniem sterowania (oryginalny
prolog startuje z czystym stanem jak przy zwykłym wejściu). Semantyka
grup NIEPUSTYCH: bajt-w-bajt ciało oryginału (diff = sam blok).

Użycie: python3 gen_m8_guard.py <src.sass> <dst.sass> <shift6|shift7|div192>
       [rows16]

div192 ([N] F-B0, k1_m8@N=6144): GROUPS=192 nie-pow2 — slot = ctaid//192
przez magic //3 po >>6 (dokladne w zakresie gridu 1152); reszta bloku =
shift7 verbatim (te same rejestry/scoreboardy, audyt bez zmian).

rows16 ([O] tor C F-C0, kanony m16): row_map (6,16) i32 — stride
eksperta 64 B zamiast 32 B (SHF *32 -> *64); test pustki BEZ zmian
(row0 — prefix-packing to twardy kontrakt builderow niezaleznie od
pojemnosci wierszy).
"""
import re
import sys

CLOBBER_R = [2, 20, 21, 24, 25]
# opcodes, dla których PIERWSZY rejestr NIE jest destem (czytają wszystko)
READ_ALL_OPS = ("STS", "STG", "ST.", "RED", "ATOM", "BRA", "EXIT", "BAR",
                "LDGSTS", "NOP", "DEPBAR", "CCTL")

GUARD_SHIFT7 = """\
    // ---- [E] m8g guard (F1 capture-safe): CTA konczy, gdy
    // row_map[expert][0] == -1 (KONTRAKT: wiersze prefix-packed od 0 —
    // gwarantowane przez build_m8_groups i device-builder). d_rmap =
    // 4. param; quad R60-63 wolny (census). Blok samodomkniety.
    [B------:R-:W4:-:S01] LDCU.64 UR4, c[0x0][0x358] ;
    [B------:R-:W0:-:S01] S2R R2, SR_CTAID.X ;
    [B------:R-:W1:-:S01] LDC.64 R20, c[0x0][0x398] ;  // d_rmap
    [B0-----:R-:W-:-:S06] SHF.R.U32.HI R2, RZ, 0x7, R2 ;  // slot = expert
    [B------:R-:W-:-:S06] SHF.L.U32 R2, R2, 0x5, RZ ;  // *32 B
    [B-1----:R-:W-:-:S06] IMAD.WIDE.U32 R20, PT, R2, 0x1, R20 ;
    [B----4-:R-:W2:-:S01] LDG.E.64 R24, desc[UR4][R20.64] ;  // row_map[e][0:2]
    [B--2---:R-:W-:-:S06] IADD3 R24, PT, PT, R24, 0x1, RZ ;  // -1 -> 0
    [B------:R-:W-:-:S08] ISETP.EQ.AND P0, PT, R24, RZ, PT ;
    [B------:R-:W-:-:S06] MOV R24, RZ ;  // dystans ISETP->@P0 >=15 cykli
    [B------:R-:W-:-:S06] MOV R24, RZ ;  // (wzorzec kanonu: predykat late)
    [B------:R-:W-:-:S05] @P0 EXIT ;  // ekspert pusty: caly CTA konczy
"""

GUARD_DIV192 = """\
    // ---- [E]+[N] m8g guard (F-B0 K=6144): CTA konczy, gdy
    // row_map[expert][0] == -1 (KONTRAKT: prefix-packing). d_rmap =
    // 4. param. GROUPS=192 nie-pow2: slot = (ctaid>>6)*0xAAAB>>17.
    [B------:R-:W4:-:S01] LDCU.64 UR4, c[0x0][0x358] ;
    [B------:R-:W0:-:S01] S2R R2, SR_CTAID.X ;
    [B------:R-:W1:-:S01] LDC.64 R20, c[0x0][0x398] ;  // d_rmap
    [B0-----:R-:W-:-:S06] SHF.R.U32.HI R2, RZ, 0x6, R2 ;  // x = ctaid>>6
    [B------:R-:W-:-:S06] IMAD R2, R2, 0xaaab, RZ ;  // magic //3 (GROUPS=192)
    [B------:R-:W-:-:S06] SHF.R.U32.HI R2, RZ, 0x11, R2 ;  // slot = expert
    [B------:R-:W-:-:S06] SHF.L.U32 R2, R2, 0x5, RZ ;  // *32 B
    [B-1----:R-:W-:-:S06] IMAD.WIDE.U32 R20, PT, R2, 0x1, R20 ;
    [B----4-:R-:W2:-:S01] LDG.E.64 R24, desc[UR4][R20.64] ;  // row_map[e][0:2]
    [B--2---:R-:W-:-:S06] IADD3 R24, PT, PT, R24, 0x1, RZ ;  // -1 -> 0
    [B------:R-:W-:-:S08] ISETP.EQ.AND P0, PT, R24, RZ, PT ;
    [B------:R-:W-:-:S06] MOV R24, RZ ;  // dystans ISETP->@P0 >=15 cykli
    [B------:R-:W-:-:S06] MOV R24, RZ ;  // (wzorzec kanonu: predykat late)
    [B------:R-:W-:-:S05] @P0 EXIT ;  // ekspert pusty: caly CTA konczy
"""

GUARD_SHIFT6 = """\
    // ---- [E] m8g guard (F1 capture-safe): CTA konczy, gdy
    // row_map[expert][0] == -1 (KONTRAKT: prefix-packing); expert =
    // slot mod 6 (12 slotow = 2 projekcje x 6). Quad R60-63 (census).
    [B------:R-:W4:-:S01] LDCU.64 UR4, c[0x0][0x358] ;
    [B------:R-:W0:-:S01] S2R R2, SR_CTAID.X ;
    [B------:R-:W1:-:S01] LDC.64 R20, c[0x0][0x398] ;  // d_rmap
    [B0-----:R-:W-:-:S06] SHF.R.U32.HI R2, RZ, 0x6, R2 ;  // slot 0..11
    [B------:R-:W-:-:S08] ISETP.GE.AND P0, PT, R2, 0x6, PT ;
    [B------:R-:W-:-:S06] MOV R24, RZ ;  // dystans ISETP->@P0 >=15 cykli
    [B------:R-:W-:-:S06] MOV R24, RZ ;
    [B------:R-:W-:-:S06] @P0 IADD3 R2, PT, PT, R2, -0x6, RZ ;  // mod 6
    [B------:R-:W-:-:S06] SHF.L.U32 R2, R2, 0x5, RZ ;  // *32 B
    [B-1----:R-:W-:-:S06] IMAD.WIDE.U32 R20, PT, R2, 0x1, R20 ;
    [B----4-:R-:W2:-:S01] LDG.E.64 R24, desc[UR4][R20.64] ;  // row_map[e][0:2]
    [B--2---:R-:W-:-:S06] IADD3 R24, PT, PT, R24, 0x1, RZ ;
    [B------:R-:W-:-:S08] ISETP.EQ.AND P0, PT, R24, RZ, PT ;
    [B------:R-:W-:-:S06] MOV R24, RZ ;  // dystans ISETP->@P0 >=15 cykli
    [B------:R-:W-:-:S06] MOV R24, RZ ;  // (wzorzec kanonu: predykat late)
    [B------:R-:W-:-:S05] @P0 EXIT ;
"""


def first_use_audit(lines):
    """Każdy rejestr klobrowany przez guard musi być w oryginalnym ciele
    najpierw PISANY (dest) — inaczej abort."""
    pending = {f"R{n}" for n in CLOBBER_R} | {"P0"}
    pat = re.compile(r"\b(R\d+|P\d)\b")
    for ln in lines:
        if not ln.lstrip().startswith("[B"):
            continue
        body = ln.split("]", 1)[1].split(";")[0]
        body = body.split("//")[0].strip()
        toks = body.split()
        if not toks:
            continue
        lead_pred = toks[0].startswith("@")
        if lead_pred:
            p = toks[0].lstrip("@!")
            if p in pending:
                raise SystemExit(f"AUDYT FAIL: {p} czytany przed zapisem: {ln}")
            body = body.split(None, 1)[1]  # zdejmij token @Px
            toks = toks[1:]
        op = toks[0]
        regs = pat.findall(body)
        if not regs:
            continue
        # dest = pierwszy rejestr (dla ISETP: pierwszy P), chyba że op
        # czyta wszystko; predykowany zapis destu liczymy jako zapis
        # (kanon jest poprawny standalone => zero zależności od wejścia)
        reads_all = any(op.startswith(x) for x in READ_ALL_OPS)
        dests = []
        if not reads_all:
            dests = [regs[0]]
            if op.startswith("ISETP"):
                dests = [r for r in regs[:2] if r.startswith("P")] or [regs[0]]
            if op.startswith(("LDG.E.128", "LDS.128", "LDC.64", "LDCU.64",
                              "LDG.E.64")):
                base = int(dests[0][1:])
                width = 4 if ".128" in op else 2
                dests = [f"R{base + i}" for i in range(width)]
        for r in regs:
            if r not in pending:
                continue
            if r in dests:
                pending.discard(r)
            else:
                raise SystemExit(f"AUDYT FAIL: {r} czytany przed zapisem: {ln}")
        if not pending:
            break
    return True


def apply_l2_opt(lines, pf2_ahead=0):
    """Opt-in direct-SASS L2 eviction transform (`--l2-opt`) for exl3-wave-m8 kernels (sm_120).

    Preserves `.regcount 64` (2 CTAs/SM occupancy on 512-thread blocks; avoids regcount=72 cliff!):
      - `k1_m8` / `uni_m8` / `ucb2_m8`: converts one-shot weight `LDG.E R*, desc[UR4][R12.64+...]` to
        `LDG.E.EF` and output `STG.E.U16` to `STG.E.EF.U16` (optionally inserts strictly in-bounds
        `CCTL.E.PF2` when `pf2_ahead > 0`).
      - `dn3_m8`: synthesizes SM120 `L2::evict_first` cache policy descriptor (`0x12f00000_00000000`)
        into unused `UR6:UR7` and redirects all 8 weight `LDGSTS.E.64` loads (`R12`/`R46`/`R48`) to
        `desc[UR6]` + `STG.E.EF.U16`.
    """
    text = "".join(lines)
    if ".regcount " not in text:
        text = text.replace("    .reg R0-R63\n", "    .reg R0-R63\n    .regcount 64\n", 1)
    lines = text.splitlines(keepends=True)

    is_dn3 = any(".entry exl3_wave_dn3" in ln for ln in lines)
    if is_dn3:
        assert not any("UR6" in ln or "UR7" in ln for ln in lines), "UR6/UR7 unexpectedly in use"
        out, injected_pol, w_cnt = [], False, 0
        for ln in lines:
            if not injected_pol and "LDCU.64 UR4, c[0x0][0x358] ;" in ln:
                out.append(ln)
                out.append("    [B------:R-:W-:-:S01] UMOV UR6, URZ ;  // L2::evict_first policy lo\n")
                out.append("    [B------:R-:W-:-:S06] UMOV UR7, 0x12f00000 ;  // L2::evict_first policy hi\n")
                injected_pol = True
                continue
            if re.search(r"LDGSTS\.E\.64 \[R10\+0x[0-9a-f]+\], desc\[UR4\]\[(R12|R46|R48)\.64\] ;", ln):
                ln = ln.replace("desc[UR4]", "desc[UR6]")
                w_cnt += 1
            elif "STG.E.U16 " in ln:
                ln = ln.replace("STG.E.U16 ", "STG.E.EF.U16 ")
            out.append(ln)
        assert injected_pol and w_cnt == 8, f"dn3 l2-opt anchor mismatch: pol={injected_pol}, w={w_cnt}"
        return out

    tile_lines, tile_offs = [], []
    for idx, ln in enumerate(lines):
        m = re.search(r"LDG\.E R\d+, desc\[UR4\]\[R12\.64\+?(0x[0-9a-fA-F]+)?\] ;", ln)
        if m:
            tile_lines.append(idx)
            tile_offs.append(int(m.group(1), 16) if m.group(1) else 0)
    tile_pos = {ln_idx: k for k, ln_idx in enumerate(tile_lines)}
    out = []
    for idx, ln in enumerate(lines):
        if idx in tile_pos:
            k = tile_pos[idx]
            out.append(ln.replace("LDG.E ", "LDG.E.EF "))
            if pf2_ahead > 0 and k + pf2_ahead < len(tile_offs) and (k % 2 == 0):
                out.append(f"    [B------:R-:W-:-:S01] CCTL.E.PF2 [R12.64+{hex(tile_offs[k + pf2_ahead])}] ;\n")
        elif "STG.E.U16 " in ln:
            out.append(ln.replace("STG.E.U16 ", "STG.E.EF.U16 "))
        else:
            out.append(ln)
    return out


def main():
    argv = list(sys.argv[1:])
    l2_opt = "--l2-opt" in argv
    if l2_opt:
        argv.remove("--l2-opt")
    pf2_ahead = 0
    for tok in list(argv):
        if tok.startswith("--pf2="):
            pf2_ahead = int(tok.split("=", 1)[1])
            argv.remove(tok)
    if l2_opt and len(argv) == 2:
        # Standalone L2-opt emission without guard injection: gen_m8_guard.py --l2-opt <src.sass> <dst.sass>
        src, dst = argv[0], argv[1]
        lines = open(src).read().splitlines(keepends=True)
        out = apply_l2_opt(lines, pf2_ahead=pf2_ahead)
        if out and out[0].startswith("//"):
            out[0] = out[0].rstrip() + " + [MOET-SASS-1] L2::evict_first (regcount=64)\n"
        open(dst, "w").write("".join(out))
        print(f"OK: {dst} (l2-opt, regcount=64, pf2_ahead={pf2_ahead})")
        return

    src, dst, mode = argv[0], argv[1], argv[2]
    guard = {"shift6": GUARD_SHIFT6, "shift7": GUARD_SHIFT7,
             "div192": GUARD_DIV192}[mode]
    if len(argv) > 3 and argv[3] == "rows16":
        # [O] m16: row_map (6,16) i32 -> stride eksperta 64 B
        old = "SHF.L.U32 R2, R2, 0x5, RZ ;  // *32 B"
        new = "SHF.L.U32 R2, R2, 0x6, RZ ;  // *64 B (rmap (6,16) [O])"
        assert old in guard, "anchor stride rmap nie znaleziony"
        guard = guard.replace(old, new)
    lines = open(src).read().splitlines(keepends=True)
    out = []
    injected_param = injected_guard = False
    body_lines = [l for l in lines if l.lstrip().startswith("[B")]
    first_use_audit(body_lines)
    for ln in lines:
        if not injected_param and ln.strip() == ".param u64 d_c":
            out.append(ln)
            out.append("    .param u64 d_rmap\n")
            injected_param = True
            continue
        if injected_param and not injected_guard and ln.lstrip().startswith("[B"):
            out.append(guard)
            injected_guard = True
        out.append(ln)
    assert injected_param and injected_guard, "anchor nie znaleziony"
    if l2_opt:
        out = apply_l2_opt(out, pf2_ahead=pf2_ahead)
    if out[0].startswith("//"):
        out[0] = out[0].rstrip() + " + [E] m8g guard pustej grupy" + (" + [MOET-SASS-1] L2::evict_first" if l2_opt else "") + "\n"
    open(dst, "w").write("".join(out))
    print(f"OK: {dst} (audyt rejestrow PASS, guard {mode}, l2_opt={l2_opt})")


if __name__ == "__main__":
    main()
