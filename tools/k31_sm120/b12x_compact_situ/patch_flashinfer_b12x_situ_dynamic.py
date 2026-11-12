#!/usr/bin/env python3
"""b12x's fused dynamic kernel with SiTU on plain MXFP4 weights, as an idempotent patcher for the installed FlashInfer.

b12x's dispatcher (_get_dynamic_kernel) builds every W4A8 dynamic kernel that is not a trellis one with the
arguments of the 64-row repack (w4a8_n64_repacked, w4a8_n64_tail), and can add external_route_plan and the inline
scale flags. The SiLU wrapper takes them; the SiTU wrapper, MoEDynamicKernelSitu, takes only what the trellis
recipe passes, so for MXFP4 weights (quant mode w4a8_mx) its constructor fails:

    TypeError: MoEDynamicKernelSitu.__init__() got an unexpected keyword argument 'w4a8_n64_repacked'

That is the kernel Kimi-K3.1-Pro's experts run on through vLLM's b12x backend, and the hybrid's calls above 8
tokens. Observed with FlashInfer 0.7.3 without a GPU, under b12x's offline compile target: for the plans vLLM's
B12xExperts makes for the K3.1 slice (implementation "dynamic" at every token count), b12x's own list of a plan's
launchers ends in this error. A plan's first launch calls the same function with the same arguments (read in the
sources, not run), so the unpatched server is expected to fail when it warms up its first MoE layer. The wrapper
file is the same in 0.7.4 and 0.7.5rc1.

This patch gives the SiTU wrapper the SiLU wrapper's optional arguments and hands them to the shared backend, which
implements both activations. For the K3.1 slices (384 or 768 rows: no 64-row repack) the 64-row arguments are
False, as they were before the dispatcher passed them.

    python3 patch_flashinfer_b12x_situ_dynamic.py [--site DIR] [--check] [--out-dir DIR]

NOT YET RUN ON A GPU. With the patch the dispatcher builds its dynamic SiTU launchers, and they compile for sm_120
without a GPU under the same offline target (1 to 4096 tokens, both rank slices); what they compute on a card is
not known.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

SITE = Path("/usr/local/lib/python3.12/dist-packages")
TARGET = Path("flashinfer/experimental/b12x/moe/_shared/kernels/situ.py")
MARK = "[vllm-moet] situ dynamic"

CLASS = "class MoEDynamicKernelSitu(MoEDynamicKernelBackend):\n"
SIG_OLD = ("        quant_recipe: str = \"nvfp4\",\n"
           "        w4a8_repacked: bool = False,\n"
           "        trellis_bits: int | None = None,\n"
           "        trellis_intermediate_hadamard: bool = False,\n"
           "        direct_routing: bool = False,\n"
           "        work_source: str = \"materialized_queue\",\n"
           "        materialize_intermediate: bool = False,\n"
           "        swiglu_limit: float | None = None,\n"
           "        swiglu_alpha: float | None = None,\n"
           "        swiglu_beta: float | None = None,\n"
           "    ):\n")
SIG_NEW = ("        quant_recipe: str = \"nvfp4\",\n"
           f"        # {MARK}: the optional arguments of the SiLU wrapper that the dispatcher passes\n"
           "        nvfp4_inline_scales: bool = False,\n"
           "        w4a8_repacked: bool = False,\n"
           "        w4a8_n64_repacked: bool = False,\n"
           "        w4a8_n64_tail: bool = False,\n"
           "        trellis_bits: int | None = None,\n"
           "        trellis_intermediate_hadamard: bool = False,\n"
           "        direct_routing: bool = False,\n"
           "        external_route_plan: bool = False,\n"
           "        work_source: str = \"materialized_queue\",\n"
           "        materialize_intermediate: bool = False,\n"
           "        swiglu_limit: float | None = None,\n"
           "        swiglu_alpha: float | None = None,\n"
           "        swiglu_beta: float | None = None,\n"
           "        w4a8_csf_inline: bool = False,\n"
           "    ):\n")
CALL_OLD = ("            quant_recipe=quant_recipe,\n"
            "            w4a8_repacked=w4a8_repacked,\n"
            "            trellis_bits=trellis_bits,\n"
            "            trellis_intermediate_hadamard=trellis_intermediate_hadamard,\n"
            "            direct_routing=direct_routing,\n"
            "            work_source=work_source,\n"
            "            materialize_intermediate=materialize_intermediate,\n"
            "            swiglu_limit=swiglu_limit,\n"
            "            swiglu_alpha=swiglu_alpha,\n"
            "            swiglu_beta=swiglu_beta,\n"
            "        )\n")
CALL_NEW = ("            quant_recipe=quant_recipe,\n"
            "            nvfp4_inline_scales=nvfp4_inline_scales,\n"
            "            w4a8_repacked=w4a8_repacked,\n"
            "            w4a8_n64_repacked=w4a8_n64_repacked,\n"
            "            w4a8_n64_tail=w4a8_n64_tail,\n"
            "            trellis_bits=trellis_bits,\n"
            "            trellis_intermediate_hadamard=trellis_intermediate_hadamard,\n"
            "            direct_routing=direct_routing,\n"
            "            external_route_plan=external_route_plan,\n"
            "            work_source=work_source,\n"
            "            materialize_intermediate=materialize_intermediate,\n"
            "            swiglu_limit=swiglu_limit,\n"
            "            swiglu_alpha=swiglu_alpha,\n"
            "            swiglu_beta=swiglu_beta,\n"
            "            w4a8_csf_inline=w4a8_csf_inline,\n"
            "        )\n")


def patch_text(src: str, name: str) -> str:
    if MARK in src:
        return src
    start = src.find(CLASS)
    if start < 0 or src.count(CLASS) != 1:
        raise SystemExit(f"{name}: the SiTU dynamic wrapper class was not found once")
    head, body = src[:start], src[start:]
    if "w4a8_n64_repacked" in body:
        return src   # a FlashInfer whose wrapper already takes the arguments
    for old in (SIG_OLD, CALL_OLD):
        n = body.count(old)
        if n != 1:
            raise SystemExit(f"{name}: anchor found {n} times in the wrapper (expected 1):\n{old}")
    return head + body.replace(SIG_OLD, SIG_NEW, 1).replace(CALL_OLD, CALL_NEW, 1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", type=Path, default=None)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args()
    if args.site is None:   # where this interpreter finds flashinfer, else the serving image's dist-packages
        import importlib.util

        spec = importlib.util.find_spec("flashinfer")
        args.site = Path(spec.origin).resolve().parent.parent if spec is not None and spec.origin else SITE
    path = args.site / TARGET
    src = path.read_text()
    out = patch_text(src, TARGET.name)
    compile(out, str(path), "exec")
    if args.check:
        if src != out:
            state = "the patch applies cleanly"
        elif MARK in src:
            state = "already patched"
        else:
            state = "not needed: the wrapper takes the arguments"
        print(f"{state} (not written)")
        return 0
    dst = path if args.out_dir is None else args.out_dir / TARGET.name
    if args.out_dir is not None:
        args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.out_dir is None and src == out:
        print(f"{path}: {'already patched' if MARK in src else 'not needed'}")
        return 0
    dst.write_text(out)
    print(f"patched {dst}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
