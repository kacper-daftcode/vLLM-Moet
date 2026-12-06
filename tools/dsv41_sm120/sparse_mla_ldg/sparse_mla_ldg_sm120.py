"""JIT loader for sparse_mla_ldg_sm120.cu: FlashInfer 0.7.2's DeepSeek-V4.1 mixed-cache sparse MLA decode kernel on
sm_120 (its text copied from the installed header at build time by gen_spec_kernel.py, with the first tile's index
words loaded before the candidate lengths) instantiated with a gather schedule that loads the candidate rows with plain
16-byte loads (one DRAM round trip per tile instead of 32-64 serialized bulk copies) and shares the fp4 -> fp8
conversion of a tile between the two producer groups, and its merge kernel with the partial rows and the attention
sink loaded before the LSE reductions. The attention math, the conversion function and the merge arithmetic are
FlashInfer's own code; output, LSE and the split scratch are bit-identical.

    from sparse_mla_ldg_sm120 import decode, supported
    decode(plan_facts, q, cache, indices, mid, mlse, output, lse, scale, lengths, sink, extra, extra_indices,
           extra_lengths, lse_scale, interleaved)

`plan_facts` is the resolved FlashInfer plan's inspect() dict (implementation 'mixed', cpb, scratch_split_stride,
block_threads, shared_bytes); the tensors are those of PreparedCall.execute. The first import compiles the extension
with torch.utils.cpp_extension.load (~2 min, cached under $TORCH_EXTENSIONS_DIR or ~/.cache/torch_extensions; the
serving image compiles it at build time) with FlashInfer's own flags for its sm120f module (fast math, O3, the FP8 /
FP4 enables, compute_120f), against the headers the installed FlashInfer ships. VLLM_MOET_SPARSE_MLA_LDG_MERGE=0
keeps FlashInfer's merge kernel (the hoisted-loads copy is the default).
"""

from __future__ import annotations

import functools
import os
from pathlib import Path

import torch

_HERE = Path(__file__).resolve().parent


def _flashinfer_data() -> Path:
    import flashinfer

    return Path(flashinfer.__file__).resolve().parent / "data"


@functools.lru_cache(maxsize=None)
def _ext():
    from torch.utils.cpp_extension import _get_build_directory, load

    import gen_spec_kernel

    data = _flashinfer_data()
    inc = data / "include"
    cccl = data / "cccl"
    name = "vllm_moet_sparse_mla_ldg_sm120"
    # the decode kernel's text, copied from the installed header with the two insertions, into the build directory
    build_dir = Path(_get_build_directory(name, verbose=False))
    gen_spec_kernel.check(gen_spec_kernel.write(build_dir))
    os.environ["TORCH_CUDA_ARCH_LIST"] = os.environ.get("VLLM_MOET_SPARSE_MLA_LDG_ARCH", "12.0f")
    flags = ["-std=c++20", "-use_fast_math", "-O3", "-DNDEBUG", "-DFLASHINFER_ENABLE_F16", "-DFLASHINFER_ENABLE_BF16",
             "-DFLASHINFER_ENABLE_FP8_E4M3", "-DFLASHINFER_ENABLE_FP8_E5M2", "-DFLASHINFER_ENABLE_FP8_E8M0",
             "-DFLASHINFER_ENABLE_FP4_E2M1", "-gencode=arch=compute_120f,code=sm_120f"]
    return load(
        name=name,
        sources=[str(_HERE / "sparse_mla_ldg_sm120.cu")],
        extra_include_paths=[str(cccl / "libcudacxx/include"), str(cccl / "cub"), str(cccl / "thrust"), str(inc),
                             str(inc / "flashinfer/attention/sparse_mla_sm120"), str(build_dir)],
        extra_cuda_cflags=flags,
        extra_cflags=["-O3", "-std=c++20"],
        verbose=False,
    )


def _configured_l2_persist_mb() -> int:
    for var in ("VLLM_MOET_SPARSE_MLA_LDG_L2_PERSIST_MB", "VLLM_MOET_L2_PERSIST_MB"):
        v = os.environ.get(var, "").strip()
        if v:
            try:
                return max(0, int(v))
            except ValueError:
                pass
    return 0


def supported(plan_facts: dict, q: torch.Tensor, extra, extra_indices) -> bool:
    """The served configuration: the mixed-cache (fp8 SWA + fp4 compressed) decode plan, 16 heads x 512 bf16 queries,
    1-16 splits, int32 indices."""
    mb = _configured_l2_persist_mb()
    if mb > 0 and torch.cuda.is_available() and not torch.cuda.is_current_stream_capturing():
        _l2_persist_mod().ensure_persisting_l2_limit(mb << 20)
    try:
        return (
            extra is not None
            and extra_indices is not None
            and plan_facts.get("implementation") == "mixed"
            and 1 <= int(plan_facts["scratch_split_stride"]) <= 16
            and q.dtype == torch.bfloat16
            and q.dim() == 3
            and q.shape[1] == 16
            and q.shape[2] == 512
            and extra_indices.dtype == torch.int32
        )
    except (KeyError, TypeError, AttributeError):
        return False


CALLS = 0  # launches so far (the test's subprocess checks the patched execute really routed here)
SWA_CALLS = 0  # SWA-only launches routed via VLLM_MOET_SPARSE_MLA_LDG_SWA=1


def supported_swa(plan_facts: dict, q: torch.Tensor, extra, extra_indices, model: int | None = None) -> bool:
    """Opt-in (VLLM_MOET_SPARSE_MLA_LDG_SWA=1) SWA-only DSV4_1 decode (DSpark Drafter + Target L0/L1)."""
    if os.environ.get("VLLM_MOET_SPARSE_MLA_LDG_SWA", "0") != "1":
        return False
    try:
        return (
            extra is None
            and extra_indices is None
            and (model is None or int(model) == 5)
            and plan_facts.get("implementation") == "ordinary"
            and plan_facts.get("numeric_route") == "fp8"
            and int(plan_facts.get("variant", -1)) == 0
            and int(plan_facts.get("row_stride_bytes", -1)) == 528
            and 1 <= int(plan_facts["scratch_split_stride"]) <= 16
            and q.dtype == torch.bfloat16
            and q.dim() == 3
            and q.shape[1] == 16
            and q.shape[2] == 512
        )
    except (KeyError, TypeError, AttributeError, ValueError):
        return False


def decode_swa(plan_facts: dict, q, cache, indices, mid, mlse, output, lse, scale, lengths, sink,
               lse_scale, interleaved: bool, swa_na: bool | None = None) -> None:
    global SWA_CALLS
    SWA_CALLS += 1
    if SWA_CALLS == 1:
        import sys
        dev = q.device.index if q.device.index is not None else torch.cuda.current_device()
        print(f"[vllm-moet sparse_mla_ldg_swa, device {dev}] active (T={int(q.shape[0])}, splits={int(plan_facts['scratch_split_stride'])}, cpb={int(plan_facts['cpb'])}, swa_na={os.environ.get('VLLM_MOET_SPARSE_MLA_LDG_SWA_NA', '1')})", file=sys.stderr, flush=True)
    hoisted = os.environ.get("VLLM_MOET_SPARSE_MLA_LDG_MERGE", "1") != "0"
    if swa_na is None:
        swa_na = os.environ.get("VLLM_MOET_SPARSE_MLA_LDG_SWA_NA", "1") != "0"
    _ext().sparse_mla_decode_ldg_swa(
        q, cache, indices, mid, mlse, output, lse, int(plan_facts["scratch_split_stride"]),
        float(scale), lengths, sink, bool(interleaved), float(lse_scale),
        int(plan_facts["cpb"]), hoisted, bool(swa_na),
    )


def _l2_persist_mod():
    import sys

    l2_dir = str(_HERE.parent / "moe_l2")
    if l2_dir not in sys.path:
        sys.path.insert(0, l2_dir)
    import l2_persist_sm120  # type: ignore[import-not-found]

    return l2_persist_sm120


def decode(plan_facts: dict, q, cache, indices, mid, mlse, output, lse, scale, lengths, sink, extra, extra_indices,
           extra_lengths, lse_scale, interleaved: bool, extra_na: bool | None = None,
           l2_persist_mb: int | None = None) -> None:
    global CALLS
    CALLS += 1
    hoisted = os.environ.get("VLLM_MOET_SPARSE_MLA_LDG_MERGE", "1") != "0"
    if extra_na is None:
        # Opt-in: VLLM_MOET_SPARSE_MLA_LDG_EXTRA_NA=1 uses zero-reg LDG.E.NA.128.CONSTANT
        # (ld.global.nc.L1::no_allocate) on compressed FP4 KV gather rows (default off).
        extra_na = os.environ.get("VLLM_MOET_SPARSE_MLA_LDG_EXTRA_NA", "0") == "1"
    if l2_persist_mb is None:
        l2_persist_mb = _configured_l2_persist_mb()
    ext = _ext()
    if l2_persist_mb > 0 and cache is not None:
        lp = _l2_persist_mod()
        with lp.l2_persist_window(cache, limit_mb=l2_persist_mb, clear_on_exit=False):
            ext.sparse_mla_decode_ldg(
                q, cache, indices, mid, mlse, output, lse, int(plan_facts["scratch_split_stride"]),
                float(scale), lengths, sink, extra, extra_indices, extra_lengths, bool(interleaved),
                float(lse_scale), int(plan_facts["cpb"]), int(plan_facts["block_threads"]),
                int(plan_facts["shared_bytes"]), hoisted, bool(extra_na),
            )
        return
    ext.sparse_mla_decode_ldg(q, cache, indices, mid, mlse, output, lse, int(plan_facts["scratch_split_stride"]),
                              float(scale), lengths, sink, extra, extra_indices, extra_lengths, bool(interleaved),
                              float(lse_scale), int(plan_facts["cpb"]), int(plan_facts["block_threads"]),
                              int(plan_facts["shared_bytes"]), hoisted, bool(extra_na))
