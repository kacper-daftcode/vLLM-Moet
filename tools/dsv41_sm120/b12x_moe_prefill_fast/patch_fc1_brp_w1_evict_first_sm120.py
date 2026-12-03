#!/usr/bin/env python3
"""Opt-in direct-SASS patcher for DS4.1 served MoE prefill fc1 (`fc1s.g18_BrP.frozen.sass`).

Tags all 14 one-shot W1 weight `LDGSTS.E.BYPASS.128` loads with SM120's `L2::evict_first`
cache-policy descriptor (`0x12f00000_00000000`) synthesized into dead, already-allocated
uniform registers `UR4:UR5` (0 extra instructions, 0 extra GPRs, 0 extra URs, 0 EIATTR
offset drift), and inserts read-barrier wait `B0` at `L_3200:` before `UR4:UR5` are
reused so `CUBIT_VERIFY_FLOW` reports 0 RAW, 0 WAR, and 0 uniform-register WARs.

Verified on RTX PRO 6000 Blackwell (sm_120, T=256 & T=4096):
  - Bit-exact (`torch.equal` on int16 view) & deterministic vs baseline `fc1s.g18_BrP`
  - Standalone `fc1` (T=4096, CUPTI paired A-B-B-A): 927.8 -> 866.2 us (-6.64%)
  - Combined `fc1 + fc2`: 1519.4 -> 1458.3 us (-4.02%)

Usage:
  python3 patch_fc1_brp_w1_evict_first_sm120.py <in.frozen.sass> <out.frozen.sass>
"""
from __future__ import annotations

import sys
from pathlib import Path


def patch_fc1_brp_frozen(text: str) -> str:
    lines = text.splitlines(keepends=True)

    # Locate the two W1 LDGSTS.E.BYPASS.128 blocks (L_2e50 and L_3020) and L_3200
    l2e50 = next(i for i, l in enumerate(lines) if l.startswith("L_2e50:"))
    l3020 = next(i for i, l in enumerate(lines) if l.startswith("L_3020:"))
    l3200 = next(i for i, l in enumerate(lines) if l.startswith("L_3200:"))

    # Safety audit: UR4 and UR5 must be completely unused between L_2e50 and L_3200,
    # and L_3200 must immediately overwrite UR5 (S2UR UR5, ...) before UR4 (UMOV UR4, ...).
    for i in range(l2e50, l3200):
        assert "UR4" not in lines[i] and "UR5" not in lines[i], (
            f"unexpected UR4/UR5 use at line {i + 1}: {lines[i].strip()}"
        )
    assert "S2UR UR5, SR_CgaCtaId ;" in lines[l3200], f"unexpected L_3200: {lines[l3200].strip()}"

    # Replace the first two dummy `@!PT LDS RZ, [RZ] ;` slots in each W1 block with
    # `UMOV UR4, URZ ;` and `UMOV UR5, 0x12f00000 ;` (SM120 createpolicy L2::evict_first).
    patched_blocks = 0
    for start, end in ((l2e50, l3020), (l3020, l3200)):
        pads = [i for i in range(start, end) if "@!PT LDS RZ, [RZ] ;" in lines[i]]
        assert len(pads) >= 3, f"expected >=3 @!PT LDS pads in [{start+1},{end+1}), got {len(pads)}"
        lines[pads[0]] = "    [B------:R-:W-:Y:S01] UMOV UR4, URZ ;\n"
        lines[pads[1]] = "    [B------:R-:W-:Y:S01] UMOV UR5, 0x12f00000 ;\n"
        patched_blocks += 1
    assert patched_blocks == 2

    # Point all 14 W1 `LDGSTS.E.BYPASS.128` weight loads at `desc[UR4]`.
    w1_count = 0
    for i in range(l2e50, l3200):
        if "LDGSTS.E.BYPASS.128 " in lines[i] and "desc[UR8]" in lines[i]:
            lines[i] = lines[i].replace("desc[UR8]", "desc[UR4]")
            w1_count += 1
    assert w1_count == 14, f"expected 14 W1 LDGSTS.E.BYPASS.128 loads, got {w1_count}"

    # Add read-barrier wait B0 on L_3200 before UR5/UR4 are overwritten (0 UR-WAR warnings).
    assert "[B------:" in lines[l3200], f"unexpected wait mask on L_3200: {lines[l3200].strip()}"
    lines[l3200] = lines[l3200].replace("[B------:", "[B0-----:", 1)

    return "".join(lines)


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__.strip(), file=sys.stderr)
        return 2
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    out = patch_fc1_brp_frozen(src.read_text())
    dst.write_text(out)
    print(f"OK: wrote {dst} (14x W1 LDGSTS.E.BYPASS.128 -> desc[UR4] L2::evict_first, B0 WAR-clean)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
