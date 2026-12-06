#!/usr/bin/env python3
"""SiTU in b12x's compact W4A8 micro path, as an idempotent patcher for the installed FlashInfer.

b12x serves Kimi-K3's SiTU activation through its dynamic kernel only: the compact micro path (projections stored as
bf16 -> activation at a bf16 boundary -> per-route FC2 rows -> top-k sum), whose arithmetic the CPU expert kernel of
this line reproduces, computes SwiGLU and is dispatched for SiLU alone. The compact kernels themselves take the K3.1
geometry (K = 3584, 384 or 768 intermediate rows per rank, the ordinary prepared weight layout). This patch adds the
activation as a parameter:

  - _shared/kernels/w4a8_compact_activation.py: W4A8CompactMicroActivationKernel(activation="situ") computes
    (beta * tanh(gate / beta) * sigmoid(gate)) * (linear_beta * tanh(up / linear_beta)) with K3's constants - the
    expression of b12x's dynamic and phase-1 kernels - where it computed gate * sigmoid(gate) * up; the bf16 rounding
    of the product and the MXFP8 requantization are unchanged.
  - _shared/kernels/w4a8_compact_micro.py: launch_w4a8_compact_micro(..., activation="situ") and the compiled
    launcher's cache keys carry it.

b12x's dispatcher is not touched: nothing selects activation="situ" until a caller of launch_w4a8_compact_micro asks
for it, and every existing call compiles the kernels it compiled before.

NOT YET RUN ON A GPU. `--check` verifies the anchors and that the patched files are valid Python; the patched
launcher compiles for sm_120 without a GPU (compile_offline.py, which also reads the activation's instructions in
the PTX). What it computes still has to be compared with b12x's dynamic SiTU path on a card.

    python3 patch_flashinfer_b12x_compact_situ.py [--site DIR] [--check] [--out-dir DIR]

`--site`: the directory that holds the `flashinfer` package (default: where this interpreter imports it from).
`--out-dir`: write the patched files there instead of in place (for inspection).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

SITE = Path("/usr/local/lib/python3.12/dist-packages")
KERNELS = Path("flashinfer/experimental/b12x/moe/_shared/kernels")
MARK = "[vllm-moet] compact situ"

# ---- w4a8_compact_activation.py ---------------------------------------------------------------------------------
ACT_IMPORT_OLD = "from b12x._lib.intrinsics import (\n    FLOAT8_E4M3_MAX,\n"
ACT_IMPORT_NEW = (f"# {MARK}\n"
                  "from b12x.moe._shared.kernels.activations import (\n"
                  "    SITU,\n"
                  "    SITU_DEFAULT_BETA,\n"
                  "    SITU_DEFAULT_LINEAR_BETA,\n"
                  ")\n"
                  "from b12x._lib.intrinsics import (\n    FLOAT8_E4M3_MAX,\n")
ACT_CTOR_OLD = ("        *,\n"
                "        swiglu_limit: float | None,\n"
                "        fast_math: bool,\n"
                "    ):\n"
                "        self.n = int(n)\n"
                "        self.num_experts = int(num_experts)\n")
ACT_CTOR_NEW = ("        *,\n"
                "        swiglu_limit: float | None,\n"
                "        fast_math: bool,\n"
                "        activation: str = \"silu\",\n"
                "    ):\n"
                f"        # {MARK}: \"situ\" = Kimi-K3's activation at the same bf16 boundary\n"
                "        if activation not in (\"silu\", SITU):\n"
                "            raise ValueError(f\"compact W4A8 micro activation: unsupported {activation!r}\")\n"
                "        if activation == SITU and swiglu_limit is not None:\n"
                "            raise ValueError(\"swiglu_limit is not part of the situ activation contract\")\n"
                "        self.is_situ = activation == SITU\n"
                "        self.n = int(n)\n"
                "        self.num_experts = int(num_experts)\n")
ACT_EXPR_OLD = ("                        value[i] = cutlass.BFloat16(gate[i] * sigmoid * up[i]).to(\n"
                "                            cutlass.Float32\n"
                "                        )\n")
ACT_EXPR_NEW = ("                        if cutlass.const_expr(self.is_situ):\n"
                f"                            # {MARK}: the dynamic / phase-1 kernels' expression\n"
                "                            beta = cutlass.Float32(SITU_DEFAULT_BETA)\n"
                "                            linear_beta = cutlass.Float32(SITU_DEFAULT_LINEAR_BETA)\n"
                "                            situ_gate = (\n"
                "                                beta\n"
                "                                * cute.math.tanh(gate[i] / beta, fastmath=self.fast_math)\n"
                "                                * sigmoid\n"
                "                            )\n"
                "                            situ_up = linear_beta * cute.math.tanh(\n"
                "                                up[i] / linear_beta,\n"
                "                                fastmath=self.fast_math,\n"
                "                            )\n"
                "                            value[i] = cutlass.BFloat16(situ_gate * situ_up).to(\n"
                "                                cutlass.Float32\n"
                "                            )\n"
                "                        else:\n"
                "                            value[i] = cutlass.BFloat16(gate[i] * sigmoid * up[i]).to(\n"
                "                                cutlass.Float32\n"
                "                            )\n")

# ---- w4a8_compact_micro.py --------------------------------------------------------------------------------------
# the launcher class: one more constructor argument, handed to the activation kernel
CM_CLASS_OLD = ("        fast_math: bool,\n"
                "        csf_inline: bool = False,\n"
                "    ):\n"
                "        self.capacity = max_tokens\n")
CM_CLASS_NEW = ("        fast_math: bool,\n"
                "        csf_inline: bool = False,\n"
                f"        activation: str = \"silu\",  # {MARK}\n"
                "    ):\n"
                "        self.capacity = max_tokens\n")
CM_ACT_OLD = ("            swiglu_limit=swiglu_limit,\n"
              "            fast_math=fast_math,\n"
              "        )\n"
              "        self.phase2 = W4A8MaterializedPhase2Kernel(\n")
CM_ACT_NEW = ("            swiglu_limit=swiglu_limit,\n"
              "            fast_math=fast_math,\n"
              "            activation=activation,\n"
              "        )\n"
              "        self.phase2 = W4A8MaterializedPhase2Kernel(\n")
# the compiled launcher: the argument, its use, and both cache keys
CM_COMPILED_SIG_OLD = ("    swiglu_limit: float | None,\n"
                       "    fast_math: bool,\n"
                       "    csf_inline: bool = False,\n"
                       "):\n"
                       "    launch = _DirectW4A8CompactLaunch(\n")
CM_COMPILED_SIG_NEW = ("    swiglu_limit: float | None,\n"
                       "    fast_math: bool,\n"
                       "    csf_inline: bool = False,\n"
                       f"    activation: str = \"silu\",  # {MARK}\n"
                       "):\n"
                       "    launch = _DirectW4A8CompactLaunch(\n")
CM_COMPILED_USE_OLD = ("        fast_math=fast_math,\n"
                       "        csf_inline=csf_inline,\n"
                       "    )\n"
                       "    ids_type = cutlass.Int32 if ids_dtype == torch.int32 else cutlass.Int64\n")
CM_COMPILED_USE_NEW = ("        fast_math=fast_math,\n"
                       "        csf_inline=csf_inline,\n"
                       "        activation=activation,\n"
                       "    )\n"
                       "    ids_type = cutlass.Int32 if ids_dtype == torch.int32 else cutlass.Int64\n")
CM_KEY1_OLD = ("            fast_math,\n"
               "            *((\"csf_inline\",) if csf_inline else ()),\n"
               "        ),\n"
               "    )\n"
               "    return b12x_compile(\n")
CM_KEY1_NEW = ("            fast_math,\n"
               "            *((\"csf_inline\",) if csf_inline else ()),\n"
               "            *((\"situ\",) if activation == \"situ\" else ()),\n"
               "        ),\n"
               "    )\n"
               "    return b12x_compile(\n")
CM_KEY2_OLD = ("                fast_math,\n"
               "                *((\"csf_inline\",) if csf_inline else ()),\n"
               "            ),\n"
               "        ),\n"
               "    )\n")
CM_KEY2_NEW = ("                fast_math,\n"
               "                *((\"csf_inline\",) if csf_inline else ()),\n"
               "                *((\"situ\",) if activation == \"situ\" else ()),\n"
               "            ),\n"
               "        ),\n"
               "    )\n")
# the public launcher: the keyword and its hand-off
CM_LAUNCH_SIG_OLD = ("    max_active_clusters: int | None = None,\n"
                     "    csf_inline: bool = False,\n"
                     ") -> torch.Tensor:\n")
CM_LAUNCH_SIG_NEW = ("    max_active_clusters: int | None = None,\n"
                     "    csf_inline: bool = False,\n"
                     f"    activation: str = \"silu\",  # {MARK}\n"
                     ") -> torch.Tensor:\n")
CM_LAUNCH_USE_OLD = ("        swiglu_limit,\n"
                     "        fast_math,\n"
                     "        csf_inline,\n"
                     "    )\n"
                     "    ids = topk_ids.reshape(-1)\n")
CM_LAUNCH_USE_NEW = ("        swiglu_limit,\n"
                     "        fast_math,\n"
                     "        csf_inline,\n"
                     "        activation,\n"
                     "    )\n"
                     "    ids = topk_ids.reshape(-1)\n")

TARGETS = {
    "w4a8_compact_activation.py": [(ACT_IMPORT_OLD, ACT_IMPORT_NEW), (ACT_CTOR_OLD, ACT_CTOR_NEW), (ACT_EXPR_OLD, ACT_EXPR_NEW)],
    "w4a8_compact_micro.py": [(CM_CLASS_OLD, CM_CLASS_NEW), (CM_ACT_OLD, CM_ACT_NEW), (CM_COMPILED_SIG_OLD, CM_COMPILED_SIG_NEW),
                              (CM_COMPILED_USE_OLD, CM_COMPILED_USE_NEW), (CM_KEY1_OLD, CM_KEY1_NEW), (CM_KEY2_OLD, CM_KEY2_NEW),
                              (CM_LAUNCH_SIG_OLD, CM_LAUNCH_SIG_NEW), (CM_LAUNCH_USE_OLD, CM_LAUNCH_USE_NEW)],
}


def patch_text(src: str, pairs: list[tuple[str, str]], name: str) -> str:
    if MARK in src:
        return src
    for old, _ in pairs:
        n = src.count(old)
        if n != 1:
            raise SystemExit(f"{name}: anchor found {n} times (expected 1):\n{old}")
    for old, new in pairs:
        src = src.replace(old, new, 1)
    return src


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
    patched = {}
    for name, pairs in TARGETS.items():
        path = args.site / KERNELS / name
        src = path.read_text()
        out = patch_text(src, pairs, name)
        compile(out, str(path), "exec")
        patched[name] = (path, src, out)
    if args.check:
        state = "already patched" if all(src == out for _, src, out in patched.values()) else "patches apply cleanly"
        print(f"{state} (not written)")
        return 0
    for name, (path, src, out) in patched.items():
        dst = path if args.out_dir is None else args.out_dir / name
        if args.out_dir is not None:
            args.out_dir.mkdir(parents=True, exist_ok=True)
        if args.out_dir is None and src == out:
            print(f"{path}: already patched")
            continue
        dst.write_text(out)
        print(f"patched {dst}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
