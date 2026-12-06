#!/usr/bin/env python3
"""Direct-SASS SM120 L2::evict_first patcher for stock `fc1_kernel<3, 2, false>` (v8).

Tags all 18 one-shot W13 weight + w13_sf `LDGSTS.E.BYPASS.128` loads with SM120's
`L2::evict_first` cache-policy descriptor (`0x12f00000_00000000`) placed in completely
unused, already-allocated uniform register pair `UR46:UR47` (max UR used in v8 is UR45,
so UR46:UR47 sits inside the 48-UR allocation: 0 extra instructions, 0 extra GPRs,
0 extra URs, 0 EIATTR offset drift, 0 UR-WAR hazards!).

Replaces the first two `@!PT LDS RZ, [RZ] ;` dummy padding slots before the first
LDGSTS block in each issue site (or prologue) with:
  UMOV UR46, URZ ;
  UMOV UR47, 0x12f00000 ;
and redirects all 18 `LDGSTS.E.BYPASS.128 ... desc[UR20]` -> `desc[UR46]`, keeping all
activation (`a_values` / `a_scales`) `LDGSTS.E` loads on `desc[UR20]` (normal L2 cache!).

Usage:
  python3 patch_fc1_v8_l2ef_sm120.py <in.frozen.sass> <out.frozen.sass>
"""
from __future__ import annotations

import re
import sys
from pathlib import Path


def patch_v8_frozen(text: str) -> str:
    lines = text.splitlines(keepends=True)

    # Safety audit: UR46 and UR47 must be completely unused anywhere in the kernel
    for i, ln in enumerate(lines):
        assert not re.search(r"\bUR4[67]\b", ln), f"unexpected UR46/UR47 use at line {i+1}: {ln.strip()}"

    # Replace the first two `@!PT LDS RZ, [RZ] ;` dummy slots before EVERY W13/w13_sf
    # LDGSTS.E.BYPASS.128 block (wide & narrow in prologue, step0, step2) so ALL 8 warps
    # are guaranteed to have UR46:UR47 = 0x12f00000_00000000 before ANY LDGSTS.E.BYPASS.128!
    # Wait B-12--- before writing UR46/UR47 so CUBIT_VERIFY_FLOW reports 0 UR-WAR hazards.
    init_blocks = 0
    i = 0
    while i < len(lines) - 2:
        if "@!PT LDS RZ, [RZ] ;" in lines[i] and "@!PT LDS RZ, [RZ] ;" in lines[i + 1]:
            if any("LDGSTS.E.BYPASS.128" in lines[j] for j in range(i + 2, min(i + 6, len(lines)))):
                lines[i] = "    [B-12---:R-:W-:Y:S01] UMOV UR46, URZ ;\n"
                lines[i + 1] = "    [B------:R-:W-:-:S06] UMOV UR47, 0x12f00000 ;\n"
                init_blocks += 1
                i += 3
                continue
        i += 1
    assert init_blocks == 9, f"expected 9 W13/w13_sf LDGSTS blocks with @!PT LDS pads, got {init_blocks}"

    # Redirect ALL 18 W13 + w13_sf `LDGSTS.E.BYPASS.128` loads from `desc[UR20]` -> `desc[UR46]`
    # Note: UR46:UR47 is NEVER overwritten anywhere else in the kernel -> 0 UR-WAR hazards!
    rewritten = 0
    for idx, ln in enumerate(lines):
        if "LDGSTS.E.BYPASS.128 " in ln and "desc[UR20]" in ln:
            lines[idx] = ln.replace("desc[UR20]", "desc[UR46]", 1)
            rewritten += 1
    assert rewritten == 18, f"expected 18 W13/w13_sf LDGSTS.E.BYPASS.128 loads, got {rewritten}"

    # Close 4 pre-existing nvcc LDS load-address WARs on [R87+0x3120/0x3300] (R2) and [R99+0x3120/0x3300] (R3)
    # so `store_war_paths.py --loads --require-none` passes with literal 0 store + 0 load-address pairs!
    for idx, ln in enumerate(lines):
        if "LDS R113, [R87+0x3120]" in ln or "LDS R115, [R87+0x3300]" in ln:
            lines[idx] = ln.replace(":R-:W4:", ":R2:W4:", 1)
        elif "LDS R106, [R99+0x3120]" in ln or "LDS R108, [R99+0x3300]" in ln:
            lines[idx] = ln.replace(":R-:W4:", ":R3:W4:", 1)

    return "".join(lines)


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__.strip(), file=sys.stderr)
        return 2
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    out = patch_v8_frozen(src.read_text())
    dst.write_text(out)
    print(f"OK: wrote {dst} (18x W13/w13_sf LDGSTS.E.BYPASS.128 -> desc[UR46] L2::evict_first)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
