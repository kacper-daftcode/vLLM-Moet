#!/usr/bin/env python3
"""Pinned native cubit_cr17_r2 texts for the sm_120 MXFP8 GEMV extension (vllm_moet_mxfp8_gemv_sm120).

Each pinned text (gemv_texts/<file>) is the exact .text.<sym> section bytes of one kernel scheduled
natively from the compiler's text (0 Python SASS post-patches, 0 __raw__ words). This step writes
every pinned text of gemv_texts/gemv_texts.json over its kernel's .text section inside the built
extension: the sm_120 cubin lies verbatim in the .so's fat binary, every section keeps its exact
size, and nothing outside the written sections moves. Kernels listed in `kernels` without an entry
in `texts` (such as woa_v3c_mt2..mt4) are verified to retain their compiler text untouched.

  splice_gemv_texts.py [--so PATH] [--texts DIR]         write every pinned text (idempotent)
  splice_gemv_texts.py [--so PATH] [--texts DIR] --check 0 = every pinned text stands in place and
                                                         every unpinned manifest kernel holds its
                                                         compiler text; else 1

It refuses (exit 1, nothing written) unless every kernel of the manifest exists in exactly one
embedded cubin with its pinned size, every unpinned kernel holds `compiler_sha256`, and every
pinned kernel holds either `compiler_sha256` or already its pinned `sha256`. After writing it reads
the file back and verifies every written section and byte-invariance outside the written spans.
Default --so: $TORCH_EXTENSIONS_DIR/<name>/<name>.so. CPU only: no device, no import of torch."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
import struct
import sys
from pathlib import Path

NAME = "vllm_moet_mxfp8_gemv_sm120"
HERE = Path(__file__).resolve().parent


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def elf_sections(buf: bytes, base: int):
    """{section name: (offset in buf, size)} of the ELF64 little-endian image at `base`, or None."""
    if buf[base:base + 4] != b"\x7fELF" or len(buf) < base + 0x40 or buf[base + 4] != 2 or buf[base + 5] != 1:
        return None
    shoff, = struct.unpack_from("<Q", buf, base + 0x28)
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", buf, base + 0x3A)
    if shentsize != 64 or shnum == 0 or shstrndx >= shnum or base + shoff + shnum * 64 > len(buf):
        return None
    raw = [struct.unpack_from("<IIQQQQIIQQ", buf, base + shoff + i * 64) for i in range(shnum)]
    so, ss = raw[shstrndx][4], raw[shstrndx][5]
    if base + so + ss > len(buf):
        return None
    strtab = buf[base + so:base + so + ss]
    out = {}
    for name, typ, _flags, _addr, off, size, _link, _info, _align, _entsize in raw:
        end = strtab.find(b"\0", name)
        if name >= len(strtab) or end < 0:
            return None
        if typ != 8:  # SHT_NOBITS has no bytes in the file
            if base + off + size > len(buf):
                return None
            out[strtab[name:end].decode("ascii", "replace")] = (base + off, size)
    return out


def find_cubin(buf: bytes, symbols: list[str]):
    """The one ELF image inside buf that has the .text section of any of `symbols`: its section table."""
    hits = []
    i = buf.find(b"\x7fELF")
    while i >= 0:
        secs = elf_sections(buf, i)
        if secs is not None and any(".text." + s in secs for s in symbols):
            hits.append(secs)
        i = buf.find(b"\x7fELF", i + 1)
    if len(hits) != 1:
        raise SystemExit(
            f"gemv texts: REFUSED - {len(hits)} cubin image(s) with the manifest's kernels in the extension, "
            "exactly one is expected"
        )
    return hits[0]


def load_manifest(texts: Path):
    """The manifest with every text's bytes read and checked against its digest and its kernel's size."""
    man = json.loads((texts / "gemv_texts.json").read_text(encoding="utf-8"))
    kernels = man["kernels"]
    if not kernels:
        raise SystemExit("gemv texts: the manifest names no kernels")
    seen = set()
    for t in man["texts"]:
        k = kernels.get(t["kernel"])
        if k is None or t["kernel"] in seen:
            raise SystemExit(f"gemv texts: text {t['name']}: unknown kernel {t['kernel']!r}, or a second text for it")
        seen.add(t["kernel"])
        body = (texts / t["file"]).read_bytes()
        if sha(body) != t["sha256"]:
            raise SystemExit(f"gemv texts: {t['file']} has sha256 {sha(body)}, the manifest pins {t['sha256']}")
        if len(body) != k["text_bytes"]:
            raise SystemExit(f"gemv texts: {t['file']} has {len(body)} bytes, the text of {t['kernel']} has {k['text_bytes']}")
        if sha(body) == k["compiler_sha256"]:
            raise SystemExit(f"gemv texts: {t['file']} IS the compiler's text of {t['kernel']} - not a text to pin")
        t["_bytes"] = body
    return man


def sec(buf: bytes, secs: dict, symbol: str):
    hit = secs.get(".text." + symbol)
    return None if hit is None else (hit[0], hit[1], buf[hit[0]:hit[0] + hit[1]])


def survey(buf: bytes, man: dict):
    """Per kernel: what its .text section holds. Returns (rows, problems, writes)."""
    kernels = man["kernels"]
    texts = {t["kernel"]: t for t in man["texts"]}
    secs = find_cubin(buf, [k["symbol"] for k in kernels.values()])
    rows, problems, writes = [], [], []
    for kid, k in kernels.items():
        t = texts.get(kid)
        own = sec(buf, secs, k["symbol"])
        if own is None:
            problems.append(f"{kid}: the extension has no kernel {k['kernel']}")
            continue
        if own[1] != k["text_bytes"]:
            problems.append(f"{kid}: the kernel's text has {own[1]} bytes, the manifest says {k['text_bytes']}")
            continue
        d_own = sha(own[2])

        def what(d: str) -> str:
            if d == k["compiler_sha256"]:
                return "the compiler's text"
            if t and d == t["sha256"]:
                return f"the pinned text {t['name']}"
            return f"ANOTHER text ({d[:16]})"

        if t is None:
            rows.append(f"{kid} [{k['kernel']}]: {what(d_own)} (held at compiler text)")
            if d_own != k["compiler_sha256"]:
                problems.append(
                    f"{kid}: holds {what(d_own)}, not the compiler's text {k['compiler_sha256'][:16]} "
                    "(unpinned kernel must remain untouched)"
                )
        else:
            rows.append(f"{kid} [{k['kernel']}]: {what(d_own)}")
            if d_own == k["compiler_sha256"]:
                writes.append((kid, t, own, own[2]))
            elif d_own != t["sha256"]:
                problems.append(
                    f"{kid}: holds {what(d_own)} - neither the compiler's text {k['compiler_sha256'][:16]} "
                    f"nor the pinned text {t['sha256'][:16]}"
                )
    return rows, problems, writes


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--so", type=Path, default=None)
    ap.add_argument("--texts", type=Path, default=HERE / "gemv_texts")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    so = a.so or Path(os.environ.get("TORCH_EXTENSIONS_DIR", "/opt/vllm-moet/torch_extensions")) / NAME / (NAME + ".so")
    man = load_manifest(a.texts)
    buf = so.read_bytes()
    print(
        f"gemv texts: {so} ({len(buf)} bytes, sha256 {sha(buf)}); "
        f"manifest {a.texts / 'gemv_texts.json'}: {len(man['texts'])} text(s) for {len(man['kernels'])} kernel(s)"
    )
    rows, problems, writes = survey(buf, man)
    for r in rows:
        print("  " + r)
    if problems:
        for p in problems:
            print("  REFUSED: " + p)
        print(f"gemv texts: {len(problems)} problem(s) - nothing written")
        return 1
    if a.check:
        if writes:
            for kid, t, _where, _ref in writes:
                print(f"  NOT SPLICED: {kid} - still holds the compiler's text, the manifest pins {t['name']}")
            print(f"gemv texts: check FAILED - {len(writes)} of {len(man['texts'])} text(s) not spliced")
            return 1
        print(
            f"gemv texts: check ok - {len(man['texts'])} of {len(man['texts'])} text(s) in place, "
            f"all {len(man['kernels']) - len(man['texts'])} unpinned kernel(s) untouched at compiler text"
        )
        return 0
    if not writes:
        print(f"gemv texts: nothing to write - {len(man['texts'])} of {len(man['texts'])} text(s) already in place")
        return 0
    new = bytearray(buf)
    spans = []
    for kid, t, (off, size, _old), ref in writes:
        new[off:off + size] = t["_bytes"]
        spans.append((off, size))
        ndiff = sum(1 for x, y in zip(ref, t["_bytes"]) if x != y)
        print(
            f"  WRITE {kid}: {t['name']} ({size} bytes, sha256 {t['sha256']}; "
            f"{ndiff} byte(s) differ from the compiler's text) at offset {off}"
        )
    new_bytes = bytes(new)
    tmp = so.with_name(so.name + ".splice.tmp")
    tmp.write_bytes(new_bytes)
    os.chmod(tmp, stat.S_IMODE(os.stat(so).st_mode))
    os.replace(tmp, so)
    got = so.read_bytes()
    outside_same = len(got) == len(buf)
    pos = 0
    for off, size in sorted(spans):
        outside_same = outside_same and got[pos:off] == buf[pos:off]
        pos = off + size
    outside_same = outside_same and got[pos:] == buf[pos:]
    _rows, problems, left = survey(got, man)
    if not outside_same or problems or left:
        print(
            f"gemv texts: READ-BACK FAILED (bytes outside sections unchanged: {outside_same}; "
            f"problems {problems}; unwritten {[w[0] for w in left]})"
        )
        return 1
    print(
        f"gemv texts: wrote {len(writes)} text(s) into {so} (sha256 {sha(got)}); read back: "
        f"each holds its pinned bytes, every byte outside the {len(spans)} section(s) is unchanged"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
