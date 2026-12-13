#!/usr/bin/env python3
"""CPU-only unit tests for splice_gemv_texts.py and gemv_texts/gemv_texts.json (no GPU, no torch).

Cases:
  manifest   tree's gemv_texts/ manifest, pinned .text files, and SHA256SUMS all agree; every
             pinned text matches its kernel's size and sha256 and differs from compiler_sha256.
  synthetic  synthetic ELF64 extension with pinned and unpinned kernels:
             - --check fails before splicing (writes nothing)
             - splice writes pinned sections in place with byte invariance outside written spans
             - unpinned kernels (e.g. woa_v3c_mt2..mt4) remain strictly at compiler_sha256
             - second splice run is idempotent ("nothing to write")
             - --check passes after splicing
             - fail-closed refusal (writes nothing) on wrong compiler_sha256, modified unpinned
               kernel, unknown third text, bad manifest digest, wrong size, text == compiler text,
               missing cubin, or duplicate cubin images.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOOL = HERE / "splice_gemv_texts.py"
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE))
import splice_gemv_texts as sp  # noqa: E402


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def blob(seed: str, n: int) -> bytes:
    out = b""
    i = 0
    while len(out) < n:
        out += hashlib.sha256(f"{seed}:{i}".encode()).digest()
        i += 1
    return out[:n]


def elf(sections: list[tuple[str, bytes | None]]) -> bytes:
    names = b"\0"
    name_off = {}
    for name, _ in sections + [(".shstrtab", b"")]:
        name_off[name] = len(names)
        names += name.encode() + b"\0"
    body = bytearray(b"\0" * 64)
    heads = [(0, 0, 0, 0)]
    for name, data in sections:
        if data is None:
            heads.append((name_off[name], 8, len(body), 4096))
        else:
            heads.append((name_off[name], 1, len(body), len(data)))
            body += data
    heads.append((name_off[".shstrtab"], 3, len(body), len(names)))
    body += names
    shoff = len(body)
    for name, typ, off, size in heads:
        body += struct.pack("<IIQQQQIIQQ", name, typ, 0, 0, off, size, 0, 0, 1, 0)
    body[0:16] = b"\x7fELF" + bytes([2, 1, 1]) + b"\0" * 9
    struct.pack_into("<HHIQQQIHHHHHH", body, 16, 2, 190, 1, 0, 0, shoff, 0, 64, 0, 0, 64, len(heads), len(heads) - 1)
    return bytes(body)


SYM = {
    "sk1": "_ZN4test7woa_sk1ILi1EEEvv",
    "mt1": "_ZN4test7woa_mt1ILi1EEEvv",
    "mt2": "_ZN4test7woa_mt2ILi2EEEvv",
}
SIZE = {"sk1": 256, "mt1": 384, "mt2": 512}
COMP = {k: blob("compiler " + k, n) for k, n in SIZE.items()}
PINNED = {"sk1": blob("pinned sk1", SIZE["sk1"]), "mt1": blob("pinned mt1", SIZE["mt1"])}


def extension(images: int = 1, change: dict | None = None, drop: set[str] | None = None) -> bytes:
    change = change or {}
    drop = drop or set()
    secs: list[tuple[str, bytes | None]] = [(".nv.info", blob("info", 128))]
    for k in ("sk1", "mt1", "mt2"):
        if k in drop:
            continue
        secs.append((".text." + SYM[k], change.get(k, COMP[k])))
        secs.append((".nv.shared." + SYM[k], None))
    image = elf(secs)
    host = b"\x7fELF" + bytes([2, 1, 1]) + blob("host", 600)
    return host + blob("pad", 256) + b"".join(image + blob(f"gap{i}", 64) for i in range(images)) + blob("tail", 200)


def manifest(d: Path, **over) -> None:
    man = {
        "kernels": {
            k: {
                "kernel": f"woa<{k}>",
                "symbol": SYM[k],
                "text_bytes": SIZE[k],
                "compiler_sha256": sha(COMP[k]),
            }
            for k in ("sk1", "mt1", "mt2")
        },
        "texts": [
            {
                "kernel": "sk1",
                "name": "sk1_cr17",
                "file": "sk1_cr17.text",
                "sha256": over.get("sk1_sha", sha(PINNED["sk1"])),
            },
            {
                "kernel": "mt1",
                "name": "mt1_cr17",
                "file": "mt1_cr17.text",
                "sha256": over.get("mt1_sha", sha(PINNED["mt1"])),
            },
        ],
    }
    d.mkdir(parents=True, exist_ok=True)
    (d / "gemv_texts.json").write_text(json.dumps(man, indent=2), encoding="utf-8")
    (d / "sk1_cr17.text").write_bytes(over.get("sk1_body", PINNED["sk1"]))
    (d / "mt1_cr17.text").write_bytes(over.get("mt1_body", PINNED["mt1"]))


def run(*args) -> tuple[int, str]:
    p = subprocess.run([sys.executable, "-B", str(TOOL), *map(str, args)], capture_output=True, text=True)
    return p.returncode, p.stdout + p.stderr


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--so", type=Path, default=None, help="optional built .so to check against tree manifest")
    a = ap.parse_args()
    fails = [0]

    def check(cond: bool, what: str) -> None:
        print(("PASS " if cond else "FAIL ") + what, flush=True)
        fails[0] += 0 if cond else 1

    # ---- tree manifest & SHA256SUMS
    gdir = HERE / "gemv_texts"
    man = sp.load_manifest(gdir)
    ks = man["kernels"]
    check(
        len(man["texts"]) == 2
        and {t["kernel"] for t in man["texts"]} == {"woa_v3c_sk1", "woa_v3c_mt1"}
        and {"woa_v3c_mt2", "woa_v3c_mt3", "woa_v3c_mt4"} <= set(ks),
        "tree manifest pins woa_v3c_sk1 + woa_v3c_mt1 and guards mt2..mt4 at compiler text",
    )
    check(
        all(len(t["_bytes"]) == ks[t["kernel"]]["text_bytes"] for t in man["texts"]),
        "every pinned gemv text matches its manifest text_bytes and sha256",
    )
    sums_lines = [
        line.strip().split()
        for line in (gdir / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    sums = {fn: digest for digest, fn in sums_lines}
    check(
        all(sums.get(t["file"]) == t["sha256"] for t in man["texts"])
        and all(sha((gdir / fn).read_bytes()) == digest for fn, digest in sums.items()),
        "gemv_texts/SHA256SUMS matches all listed files and manifest pins",
    )
    # Verify zero torch import in splice_gemv_texts.py
    check("import torch" not in TOOL.read_text(encoding="utf-8"), "splice_gemv_texts.py has zero torch import")

    # ---- synthetic extension tests
    tmp = Path(tempfile.mkdtemp(prefix="gemv_texts_test_"))
    try:
        tdir = tmp / "texts"
        manifest(tdir)
        so = tmp / "ext.so"
        orig = extension()
        so.write_bytes(orig)
        secs = sp.find_cubin(orig, list(SYM.values()))
        where = {k: secs[".text." + SYM[k]] for k in SYM}

        rc, out = run("--so", so, "--texts", tdir, "--check")
        check(rc == 1 and "NOT SPLICED: sk1" in out and so.read_bytes() == orig, "--check before splice fails (exit 1) and writes nothing")

        rc, out = run("--so", so, "--texts", tdir)
        got = so.read_bytes()
        o1, s1 = where["sk1"]
        o2, s2 = where["mt1"]
        o3, s3 = where["mt2"]
        spans = sorted([(o1, s1), (o2, s2)])
        outside_ok = len(got) == len(orig)
        pos = 0
        for off, sz in spans:
            outside_ok = outside_ok and got[pos:off] == orig[pos:off]
            pos = off + sz
        outside_ok = outside_ok and got[pos:] == orig[pos:]
        check(
            rc == 0 and got[o1:o1 + s1] == PINNED["sk1"] and got[o2:o2 + s2] == PINNED["mt1"]
            and got[o3:o3 + s3] == COMP["mt2"] and outside_ok,
            "splice writes sk1 & mt1 in place, keeps mt2 at compiler text, and preserves every outside byte",
        )

        rc, out = run("--so", so, "--texts", tdir)
        check(rc == 0 and "nothing to write" in out and so.read_bytes() == got, "second splice run is idempotent")

        rc, out = run("--so", so, "--texts", tdir, "--check")
        check(rc == 0 and "check ok" in out, "--check after splice passes (exit 0)")

        def refused(label: str, ext: bytes, needle: str, td: Path = tdir) -> None:
            p = tmp / "r.so"
            p.write_bytes(ext)
            rc_, out_ = run("--so", p, "--texts", td)
            check(rc_ == 1 and needle in out_ and p.read_bytes() == ext, f"refused, nothing written: {label}")

        refused("sk1 holds unknown third text", extension(change={"sk1": blob("third", SIZE["sk1"])}), "neither the compiler's text")
        refused("unpinned mt2 modified from compiler text", extension(change={"mt2": blob("mod", SIZE["mt2"])}), "unpinned kernel must remain untouched")
        refused("missing mt1 kernel section", extension(drop={"mt1"}), "has no kernel")
        refused("0 cubin images", extension(images=0), "0 cubin image(s)")
        refused("2 cubin images", extension(images=2), "2 cubin image(s)")

        bad_sha = tmp / "bad_sha"
        manifest(bad_sha, sk1_sha=sha(b"wrong"))
        refused("manifest digest mismatch", orig, "the manifest pins", bad_sha)

        bad_sz = tmp / "bad_sz"
        short = PINNED["sk1"][:-16]
        manifest(bad_sz, sk1_body=short, sk1_sha=sha(short))
        refused("text size mismatch", orig, "bytes, the text of", bad_sz)

        same = tmp / "same"
        manifest(same, sk1_body=COMP["sk1"], sk1_sha=sha(COMP["sk1"]))
        refused("pinned text equals compiler text", orig, "not a text to pin", same)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    if a.so is not None:
        rc, out = run("--so", a.so, "--check")
        print(out.rstrip())
        check(rc == 0, f"--check of {a.so} against tree manifest")

    print("ALL PASS" if fails[0] == 0 else f"{fails[0]} FAILED")
    return 1 if fails[0] else 0


if __name__ == "__main__":
    sys.exit(main())
