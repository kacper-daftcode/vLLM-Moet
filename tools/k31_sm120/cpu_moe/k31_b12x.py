"""ctypes bindings of the Kimi-K3.1-Pro CPU expert kernel (libcpu_moe_k31_tp{8,4}.so, cpu_moe_k31.cpp), its tables and
an fp64 reference of one expert (numpy only).

One library per slice geometry (the intermediate rows per rank are a compile-time constant): `Lib(tp)` loads
libcpu_moe_k31_tp<tp>.so from this directory (K31_CPU_MOE_LIB_TP8 / _TP4 override the paths). Two libraries can be
loaded side by side; each carries its own tables.

The SiTU tables are computed here in fp64 and rounded to fp32: gate[g] = beta * tanh(g / beta) * sigmoid(g) and
up[u] = linear_beta * tanh(u / linear_beta) for every bf16 pattern, beta = 4, linear_beta = 25 (the model's
`activation_situ_beta` / `activation_situ_linear_beta`). They are this tree's model of the activation, not a
measurement of the GPU kernel's (see the header of cpu_moe_k31.cpp).
"""
from __future__ import annotations

import ctypes
import os

import numpy as np

import k31_mxfp4 as K

_HERE = os.path.dirname(os.path.abspath(__file__))
SITU_BETA = 4.0
SITU_LINEAR_BETA = 25.0
_LIBS: dict[int, "Lib"] = {}


# ---------------------------------------------------------------------------------------------------------
# bf16 helpers (numpy has no bfloat16: bit patterns in uint16)
# ---------------------------------------------------------------------------------------------------------
def bf16_bits_to_f32(bits: np.ndarray) -> np.ndarray:
    return (np.asarray(bits).astype(np.uint32) << 16).view(np.float32)


def f32_to_bf16_bits(x: np.ndarray) -> np.ndarray:
    """Round to nearest even, finite inputs."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32).astype(np.uint64)
    u = u + 0x7FFF + ((u >> 16) & 1)
    return (u >> 16).astype(np.uint16)


def situ_tables(beta: float = SITU_BETA, linear_beta: float = SITU_LINEAR_BETA) -> tuple[np.ndarray, np.ndarray]:
    with np.errstate(over="ignore", invalid="ignore"):   # the NaN patterns: their entries are set to 0
        v = bf16_bits_to_f32(np.arange(65536, dtype=np.uint32)).astype(np.float64)
        gate = beta * np.tanh(v / beta) / (1.0 + np.exp(-v))
        up = linear_beta * np.tanh(v / linear_beta)
    gate = np.nan_to_num(gate, nan=0.0).astype(np.float32)
    up = np.nan_to_num(up, nan=0.0).astype(np.float32)
    return np.ascontiguousarray(gate), np.ascontiguousarray(up)


def inv_table() -> np.ndarray:
    """2^(127 - byte), 0 for byte 0."""
    t = np.ldexp(1.0, 127 - np.arange(256)).astype(np.float32)
    t[0] = 0.0
    return np.ascontiguousarray(t)


# ---------------------------------------------------------------------------------------------------------
# the library
# ---------------------------------------------------------------------------------------------------------
class Lib:
    def __init__(self, tp: int, path: str | None = None):
        self.tp = tp
        path = path or os.environ.get(f"K31_CPU_MOE_LIB_TP{tp}") or os.path.join(_HERE, f"libcpu_moe_k31_tp{tp}.so")
        lib = ctypes.CDLL(path)
        lib.moe_b12x_record_bytes.restype = ctypes.c_int64
        lib.moe_b12x_alloc.restype = ctypes.c_void_p
        lib.moe_b12x_alloc.argtypes = [ctypes.c_int64]
        lib.moe_b12x_free.argtypes = [ctypes.c_void_p, ctypes.c_int64]
        lib.moe_b12x_init_tables.restype = ctypes.c_int
        lib.moe_b12x_init_tables.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        lib.moe_b12x_pool_create.restype = ctypes.c_void_p
        lib.moe_b12x_pool_create.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
        lib.moe_b12x_pool_destroy.argtypes = [ctypes.c_void_p]
        lib.moe_b12x_experts_forward.restype = ctypes.c_int
        lib.moe_b12x_experts_forward.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int), ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_float, ctypes.c_float,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        lib.moe_b12x_reference_pair.restype = ctypes.c_int
        lib.moe_b12x_reference_pair.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float, ctypes.c_float, ctypes.c_float,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        lib.moe_b12x_rows_quant.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
        lib.moe_b12x_pool_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int64), ctypes.c_int]
        self.lib = lib
        self.K1 = int(lib.moe_b12x_k1())
        self.INTER_R = int(lib.moe_b12x_inter_r())
        self.N13, self.K2, self.N2 = 2 * self.INTER_R, self.INTER_R, self.K1
        self.B1, self.B2 = self.K1 // 32, self.K2 // 32
        self.RECORD_BYTES = int(lib.moe_b12x_record_bytes())
        assert self.K1 == K.LATENT and self.INTER_R == K.inter_r(tp) and self.RECORD_BYTES == K.record_bytes(tp), \
            (path, self.K1, self.INTER_R, self.RECORD_BYTES)
        self.gate, self.up = situ_tables()
        self.inv = inv_table()
        assert lib.moe_b12x_init_tables(self.gate.ctypes.data, self.up.ctypes.data, self.inv.ctypes.data) == 0

    def rows_quant(self, x_bits: np.ndarray, zero_byte: int = 0) -> tuple[np.ndarray, np.ndarray]:
        """b12x's MXFP8 rows quant of bf16 rows (bit patterns uint16 [T, K1]): e4m3 codes [T, K1] and the scale
        bytes [T, K1 / 32]."""
        xb = np.ascontiguousarray(x_bits, dtype=np.uint16)
        T = xb.shape[0]
        assert xb.shape == (T, self.K1)
        q = np.zeros((T, self.K1), dtype=np.uint8)
        s = np.zeros((T, self.B1), dtype=np.uint8)
        self.lib.moe_b12x_rows_quant(xb.ctypes.data, T, q.ctypes.data, s.ctypes.data, int(zero_byte))
        return q, s

    def reference_pair(self, record: np.ndarray, aq: np.ndarray, as_: np.ndarray, weight: float, vs1: float = 1.0,
                       vs2: float = 1.0) -> dict:
        """The scalar reference for one (token, expert): proj bf16 bits [N13], q [K2], sbytes [B2], out bits [N2]."""
        proj = np.zeros(self.N13, dtype=np.uint16)
        q = np.zeros(self.K2, dtype=np.uint8)
        sb = np.zeros(self.B2, dtype=np.uint8)
        out = np.zeros(self.N2, dtype=np.uint16)
        rec = np.ascontiguousarray(record)
        assert rec.size == self.RECORD_BYTES
        aq = np.ascontiguousarray(aq)
        as_ = np.ascontiguousarray(as_)
        rc = self.lib.moe_b12x_reference_pair(rec.ctypes.data, aq.ctypes.data, as_.ctypes.data, float(weight),
                                              float(vs1), float(vs2), proj.ctypes.data, q.ctypes.data, sb.ctypes.data,
                                              out.ctypes.data)
        assert rc == 0
        return dict(proj=proj, q=q, sbytes=sb, out=out)


def load(tp: int) -> Lib:
    if tp not in _LIBS:
        _LIBS[tp] = Lib(tp)
    return _LIBS[tp]


class Pool:
    """A worker pool pinned to the given CPUs (one CCD for one rank)."""

    def __init__(self, L: Lib, cpu_ids: list[int]):
        self.L = L
        arr = (ctypes.c_int * len(cpu_ids))(*cpu_ids)
        self.handle = L.lib.moe_b12x_pool_create(len(cpu_ids), arr)
        assert self.handle, "pool creation failed"
        self.cpu_ids = list(cpu_ids)

    def close(self):
        if self.handle:
            self.L.lib.moe_b12x_pool_destroy(self.handle)
            self.handle = None

    def stats(self, reset: bool = True) -> dict:
        """FC2 blocks / blocks through the general (truncating) path; worker 0's TSC cycles per phase."""
        buf = (ctypes.c_int64 * 8)()
        self.L.lib.moe_b12x_pool_stats(self.handle, buf, 1 if reset else 0)
        return dict(fc2_blocks=buf[0], fc2_general=buf[1], cyc_prepare=buf[2], cyc_fc1=buf[3], cyc_act=buf[4],
                    cyc_fc2=buf[5], fc2_q0=buf[6])

    def plan(self, record_ptrs: list[int], m_per_expert: list[int], token_idx: list[int], pair_weight: list[float],
             out_row: list[int]) -> tuple:
        """The C arrays of one job (reusable: a benchmark builds them once)."""
        n, P = len(record_ptrs), sum(m_per_expert)
        assert len(m_per_expert) == n and P == len(token_idx) == len(pair_weight) == len(out_row)
        return (n, (ctypes.c_void_p * max(1, n))(*record_ptrs), (ctypes.c_int * max(1, n))(*m_per_expert),
                (ctypes.c_int * max(1, P))(*token_idx), (ctypes.c_float * max(1, P))(*pair_weight),
                (ctypes.c_int * max(1, P))(*out_row), P)

    def run(self, plan: tuple, aq: np.ndarray, as_: np.ndarray, out: np.ndarray, vs1: float = 1.0, vs2: float = 1.0,
            debug: dict | None = None) -> None:
        """aq [T, K1] uint8 e4m3, as_ [T, K1 / 32] uint8; out [rows, N2] uint16 bf16 bits (rows out_row[p] written).
        debug = dict(proj [P, N13] uint16, q [P, K2] uint8, sbytes [P, B2] uint8) is filled when given."""
        L = self.L
        n, recs, ms, ti, pw, orow, P = plan
        assert aq.dtype == np.uint8 and as_.dtype == np.uint8 and out.dtype == np.uint16
        assert aq.flags.c_contiguous and as_.flags.c_contiguous and out.flags.c_contiguous
        assert aq.shape == (aq.shape[0], L.K1) and as_.shape == (aq.shape[0], L.B1) and out.shape[1] == L.N2
        pp = qq = ss = None
        if debug is not None:
            pp, qq, ss = debug["proj"].ctypes.data, debug["q"].ctypes.data, debug["sbytes"].ctypes.data
        rc = L.lib.moe_b12x_experts_forward(self.handle, n, recs, ms, ti, pw, orow, aq.shape[0], aq.ctypes.data,
                                            as_.ctypes.data, out.ctypes.data, out.shape[1], float(vs1), float(vs2),
                                            pp, qq, ss)
        if rc != 0:
            raise RuntimeError(f"moe_b12x_experts_forward rc={rc}")

    def debug_buffers(self, P: int) -> dict:
        L = self.L
        return dict(proj=np.zeros((P, L.N13), dtype=np.uint16), q=np.zeros((P, L.K2), dtype=np.uint8),
                    sbytes=np.zeros((P, L.B2), dtype=np.uint8))


class RecordArena:
    """Records in a hugepage-advised arena (the shape of the pinned expert store). Allocated and first touched by the
    calling thread: pin it to the pool's NUMA node before creating the arena."""

    def __init__(self, L: Lib, n_records: int):
        self.L = L
        self.n = n_records
        self.nbytes = n_records * L.RECORD_BYTES
        self.base = L.lib.moe_b12x_alloc(self.nbytes)
        assert self.base, "arena allocation failed"
        self.view = np.ctypeslib.as_array((ctypes.c_uint8 * self.nbytes).from_address(self.base))

    def slot(self, i: int) -> np.ndarray:
        return self.view[i * self.L.RECORD_BYTES:(i + 1) * self.L.RECORD_BYTES]

    def ptr(self, i: int) -> int:
        return self.base + i * self.L.RECORD_BYTES

    def close(self):
        if self.base:
            self.view = None
            self.L.lib.moe_b12x_free(self.base, self.nbytes)
            self.base = None


# ---------------------------------------------------------------------------------------------------------
# fp64 reference of one expert slice on the dequantized operands (layout sanity; not bit-exact)
# ---------------------------------------------------------------------------------------------------------
E4M3 = None


def e4m3_values() -> np.ndarray:
    global E4M3
    if E4M3 is None:
        c = np.arange(256)
        s, e, m = c >> 7, (c >> 3) & 15, c & 7
        v = np.where(e == 0, m * 2.0 ** -9, (8 + m) * 2.0 ** (e - 10))
        E4M3 = np.where(s == 1, -v, v)
    return E4M3


def dequant_e4m3_mx(q: np.ndarray, s: np.ndarray) -> np.ndarray:
    """codes [T, K] + scale bytes [T, K / 32] -> fp64 [T, K]."""
    return e4m3_values()[q] * np.repeat(np.ldexp(1.0, s.astype(np.int32) - 127), 32, axis=1)


def approx_forward(record: np.ndarray, tp: int, aq: np.ndarray, as_: np.ndarray, weights: np.ndarray) -> dict:
    """fp64 math for the given tokens through one slice: proj [T, 2 I] (gate | up), out [T, 3584] (weighted).
    The intermediate is NOT requantized to MXFP8 here: the kernel's output differs by that quantization's error."""
    r = K.split_record(np.asarray(record), tp)
    w1 = K.dequant(r["w1n"], r["w1s"]).astype(np.float64)
    w3 = K.dequant(r["w3n"], r["w3s"]).astype(np.float64)
    w2 = K.dequant(r["w2n"], r["w2s"]).astype(np.float64)
    x = dequant_e4m3_mx(aq, as_)
    g = x @ w1.T
    u = x @ w3.T
    y = SITU_BETA * np.tanh(g / SITU_BETA) / (1.0 + np.exp(-g)) * (SITU_LINEAR_BETA * np.tanh(u / SITU_LINEAR_BETA))
    o = y @ w2.T
    return dict(proj=np.concatenate([g, u], axis=1), out=o * np.asarray(weights, dtype=np.float64)[:, None])
