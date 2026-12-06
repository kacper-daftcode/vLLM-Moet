"""The SiTU tables of a GPU: situ_gate(g) and situ_up(u) as b12x's compact activation kernel computes them with the
SiTU patch, for every bf16 pattern, and b12x's 256-entry ue8m0 -> output scale table. The CPU expert kernel looks
these values up, so that its activation is the GPU's bit for bit.

The kernel's statements are the SiTU branch of W4A8CompactMicroActivationKernel, per element. The classes are at
module level and the DSL names are module globals: the DSL evaluates a jitted function's annotations in its module.

NOT YET RUN ON A GPU; the kernel compiles for sm_120 without one (compile_offline.py).
"""
from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import numpy as np
import torch
from cutlass.cutlass_dsl import Int32, Uint32

from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile
from b12x._lib.intrinsics import ue8m0_to_output_scale
from b12x._lib.utils import current_cuda_stream, make_ptr
from b12x.moe._shared.kernels.activations import SITU_DEFAULT_BETA, SITU_DEFAULT_LINEAR_BETA

PATTERNS = 65536


class ProbeKernel:
    def __init__(self, fast_math: bool):
        self.fast_math = bool(fast_math)

    @cute.jit
    def __call__(self, patterns: cute.Tensor, gate_out: cute.Tensor, up_out: cute.Tensor, inv_out: cute.Tensor,
                 stream: cuda.CUstream) -> None:
        self.kernel(patterns, gate_out, up_out, inv_out).launch(grid=(256, 1, 1), block=[256, 1, 1], stream=stream)

    @cute.kernel
    def kernel(self, patterns: cute.Tensor, gate_out: cute.Tensor, up_out: cute.Tensor, inv_out: cute.Tensor) -> None:
        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        i = Int32(bid) * Int32(256) + Int32(tid)
        x = patterns[i].to(cutlass.Float32)
        sigmoid = cute.arch.rcp_approx(cutlass.Float32(1.0) + cute.math.exp(-x, fastmath=self.fast_math))
        beta = cutlass.Float32(SITU_DEFAULT_BETA)
        linear_beta = cutlass.Float32(SITU_DEFAULT_LINEAR_BETA)
        gate_out[i] = beta * cute.math.tanh(x / beta, fastmath=self.fast_math) * sigmoid
        up_out[i] = linear_beta * cute.math.tanh(x / linear_beta, fastmath=self.fast_math)
        if i < Int32(256):
            inv_out[i] = ue8m0_to_output_scale(Uint32(i))


class ProbeLaunch:
    def __init__(self, fast_math: bool):
        self.kernel = ProbeKernel(fast_math)

    @cute.jit
    def __call__(self, patterns_ptr: cute.Pointer, gate_ptr: cute.Pointer, up_ptr: cute.Pointer, inv_ptr: cute.Pointer,
                 stream: cuda.CUstream):
        patterns = cute.make_tensor(patterns_ptr, cute.make_layout((PATTERNS,)))
        gate_out = cute.make_tensor(gate_ptr, cute.make_layout((PATTERNS,)))
        up_out = cute.make_tensor(up_ptr, cute.make_layout((PATTERNS,)))
        inv_out = cute.make_tensor(inv_ptr, cute.make_layout((256,)))
        self.kernel(patterns, gate_out, up_out, inv_out, stream)


def _dummy(dtype, align=16):
    return make_ptr(dtype, align, cute.AddressSpace.gmem, assumed_align=align)


def _ptr(dtype, tensor: torch.Tensor):
    return make_ptr(dtype, tensor.data_ptr(), cute.AddressSpace.gmem, assumed_align=16)


def compile_probe(fast_math: bool):
    """The probe, compiled and not launched."""
    return b12x_compile(ProbeLaunch(fast_math), _dummy(cutlass.BFloat16), _dummy(cutlass.Float32), _dummy(cutlass.Float32),
                        _dummy(cutlass.Float32), current_cuda_stream(),
                        compile_spec=KernelCompileSpec.from_key("k31.situ_table_probe", 1, (bool(fast_math),)))


def probe_tables(fast_math: bool, device) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """-> (situ_gate, situ_up) fp32 [65536], indexed by the bf16 pattern, and the output scale table fp32 [256]."""
    compiled = compile_probe(fast_math)
    bits = np.arange(PATTERNS, dtype=np.uint16)
    patterns = torch.from_numpy(bits.view(np.int16).copy()).to(device).view(torch.bfloat16)
    gate = torch.zeros(PATTERNS, dtype=torch.float32, device=device)
    up = torch.zeros(PATTERNS, dtype=torch.float32, device=device)
    inv = torch.zeros(256, dtype=torch.float32, device=device)
    compiled(_ptr(cutlass.BFloat16, patterns), _ptr(cutlass.Float32, gate), _ptr(cutlass.Float32, up), _ptr(cutlass.Float32, inv),
             current_cuda_stream())
    torch.cuda.synchronize()
    g, u = gate.cpu().numpy(), up.cpu().numpy()
    nan = np.isnan((bits.astype(np.uint32) << 16).view(np.float32))
    g[nan], u[nan] = 0.0, 0.0   # the NaN patterns never reach the tables: a defined value
    return g, u, inv.cpu().numpy()
