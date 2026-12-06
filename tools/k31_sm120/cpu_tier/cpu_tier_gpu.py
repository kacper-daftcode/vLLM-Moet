"""The CPU expert tier of one TP rank for Kimi-K3.1-Pro, GPU side: the tier of cpu_tier.py with its mailboxes in
device-mapped host memory and the capturable operations of cpu_tier_cuda.cu (step counter, publish, wait + inject).

NOT YET RUN ON A GPU: the extension compiles for sm_120 and imports; its kernels and this class wait for their
op-level tests (the DeepSeek-V4.1 hybrid's test_cpu_tier.py is the model). Without a GPU the class runs on a CPU
device with the same kernels built for the host (tier_ext, cuda_host_emu.py): their logic and this class's calls,
not CUDA's streams, graphs or mapped memory.

    tier = CpuTier(host_lib(8), n_layers, n_experts, device=torch.device("cuda", 0), **rank_cpus(rank))
    store.attach(tier); tier.start()
    # per forward (eager or captured), in order:
    tier.step_begin()
    for layer: remapped = tier.publish(layer, topk_ids, topk_weights, slot_table, a_values, a_scales, n_tokens, remapped)
               ... the GPU's MoE on `remapped` (missing pairs -1 -> zero rows) ...
               tier.wait_inject(layer, route_output)   # before the top-k sum
    tier.error()  # the engine's host loop: nonzero = a step failed closed (timeout / missing record)
"""
from __future__ import annotations

import contextlib
import ctypes
import functools
import os

import numpy as np
import torch

from cpu_tier import HostLib, TierBase

_HERE = os.path.dirname(os.path.abspath(__file__))


@functools.lru_cache(maxsize=None)
def cuda_ext(tp: int = 8):
    """The torch extension for one slice geometry (TP8: 384 intermediate rows per rank, TP4: 768). Built on first use
    (about half a minute per geometry); K31_CPU_TIER_EXT_DIR names a build directory to keep the result in, so that
    an image builds it once and its TP rank processes only load it."""
    from torch.utils.cpp_extension import load

    os.environ["TORCH_CUDA_ARCH_LIST"] = os.environ.get("MOET_CPU_TIER_ARCH", "12.0")
    inter_r = {8: 384, 4: 768}[tp]
    flags = ["-O3", "-std=c++20", f"-DMOE_INTER_R={inter_r}"]
    name = f"moet_cpu_tier_cuda_k31_tp{tp}"
    build_dir = os.environ.get("K31_CPU_TIER_EXT_DIR")
    if build_dir:
        build_dir = os.path.join(build_dir, name)
        os.makedirs(build_dir, exist_ok=True)
    return load(name=name, sources=[os.path.join(_HERE, "cpu_tier_cuda.cu")], extra_include_paths=[_HERE],
                extra_cuda_cflags=flags, extra_cflags=flags, build_directory=build_dir or None, verbose=False)


def tier_ext(device: torch.device, tp: int = 8):
    """The extension that runs the tier's kernels for tensors on `device`: cuda_ext on a GPU; on the CPU the same
    source built for the host (cuda_host_emu.py), for tests without a GPU."""
    if device.type == "cuda":
        return cuda_ext(tp)
    from cuda_host_emu import host_ext

    return host_ext(tp)


class CpuTier(TierBase):
    def __init__(self, lib: HostLib, n_layers: int, n_experts: int, pool, dispatcher_cpu: int, device: torch.device,
                 timeout_ms: float = 500.0, vs1: float = 1.0, vs2: float = 1.0, main_cpu: int | None = None):
        super().__init__(lib, n_layers, n_experts, pool, dispatcher_cpu, vs1, vs2)
        self.ext = tier_ext(device, lib.tp)
        assert self.lib.cpu_tier_request_bytes() == self.ext.request_bytes(), "host library and extension disagree on the mailbox"
        assert self.lib.cpu_tier_ack_bytes() == self.ext.ack_bytes()
        assert self.lib.cpu_tier_staging_bytes() == self.ext.staging_bytes()
        self.device, self.main_cpu = device, main_cpu
        self.timeout_ns = int(timeout_ms * 1e6)
        with torch.cuda.device(device) if device.type == "cuda" else contextlib.nullcontext():
            rb, ab, sb = self.ext.request_bytes(), self.ext.ack_bytes(), self.ext.staging_bytes()
            self.req = [self.ext.alloc_mapped(rb) for _ in range(n_layers)]
            self.ack = [self.ext.alloc_mapped(ab) for _ in range(n_layers)]
            self.staging = [self.ext.alloc_mapped(sb) for _ in range(n_layers)]
            self.err = self.ext.alloc_mapped(64)
            self.req_d = [self.ext.device_ptr(p) for p in self.req]
            self.ack_d = [self.ext.device_ptr(p) for p in self.ack]
            self.staging_d = [self.ext.device_ptr(p) for p in self.staging]
            self.err_d = self.ext.device_ptr(self.err)
            self.step_dev = torch.zeros(1, dtype=torch.int32, device=device)       # the forward counter (KPIs)
            self.seq_dev = torch.zeros(n_layers, dtype=torch.int32, device=device)  # per-layer request numbers
        for layer in range(n_layers):
            assert self.lib.cpu_tier_set_mailboxes(self.handle, layer, self.req[layer], self.ack[layer], self.staging[layer]) == 0
        self._err_view = (ctypes.c_uint32 * 16).from_address(self.err)

    def restart_from_device(self) -> None:
        """After a stop: expect every layer's next request number = its device counter + 1 (syncs the device)."""
        seq = self.seq_dev.cpu().numpy().astype(np.uint32) + 1
        arr = (ctypes.c_uint32 * self.n_layers)(*seq.tolist())
        assert self.lib.cpu_tier_start_seq(self.handle, arr) == 0
        self.started = True

    def close(self) -> None:
        had = bool(self.handle)
        super().close()
        if had:
            for p in self.req + self.ack + self.staging + [self.err]:
                self.ext.free_mapped(p)

    # ---- the captured ops -------------------------------------------------------------------------------------
    def step_begin(self) -> None:
        self.ext.step_begin(self.step_dev)

    def publish(self, layer: int, topk_ids: torch.Tensor, topk_weights: torch.Tensor, slot_table: torch.Tensor,
                a_values: torch.Tensor, a_scales: torch.Tensor, n_tokens: int, remapped: torch.Tensor) -> torch.Tensor:
        self.ext.publish(self.req_d[layer], self.seq_dev[layer:layer + 1], topk_ids, topk_weights, slot_table, remapped,
                         a_values, a_scales, int(n_tokens))
        return remapped

    def wait_inject(self, layer: int, route_output: torch.Tensor) -> None:
        self.ext.wait_inject(self.ack_d[layer], self.req_d[layer], self.staging_d[layer], self.seq_dev[layer:layer + 1],
                             route_output, self.err_d, self.timeout_ns)

    # ---- host-side observation (no device syncs) -------------------------------------------------------------
    def error(self) -> int:
        return int(self._err_view[0])

    def clear_error(self) -> None:
        self._err_view[0] = 0
