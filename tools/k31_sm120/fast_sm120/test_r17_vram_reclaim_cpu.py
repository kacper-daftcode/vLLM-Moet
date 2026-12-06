#!/usr/bin/env python3
"""100% CPU-Only Verification Suite for Kimi-K3.1-Pro + DSpark r17 VRAM Reclaim.

ZERO GPU access (`CUDA_VISIBLE_DEVICES=""`, `assert not torch.cuda.is_available()`).
Tests:
  1. Patcher idempotency, `--check`, and `py_compile` verification across all 3 patched targets:
     - `vllm/v1/attention/backends/mla/triton_mla.py`
     - `/opt/vllm-moet/k31_fast_sm120/k31_trellis_kv_sm120.py`
     - `vllm/v1/worker/gpu_worker.py`
  2. `_max_triton_mla_decode_rows` unit tests across `C=1, 2, 4, 8`,
     `max_spec_batch=2` & `4`, empty schedule `[]`, `None` schedule,
     missing `speculative_config`, and all-zero `k=0` schedule.
  3. `_DevState.mla_decode_scratch` flat total-row capacity (`max(B*splits, 12*376)`) &
     exact contiguous `(B, H, splits, 512)` + `(B, H, splits)` (= 513 fp32/slot) views
     across `(B=48, splits=1)`, `(B=6, splits=376)`, `(B=12, splits=376)`, and
     `(B=24, splits=376)`, plus `VLLM_MOET_K31_VRAM_RECLAIM=0` revert to r16 cartesian sizing.
  4. `triton_mla` workspace skip/cap logic (builder `__init__`, `reserve_workspace`,
     `register_decode_warmup`, lazy `chunked_prefill_workspace` free + on-demand prefill
     materialization, and `VLLM_MOET_K31_VRAM_RECLAIM=0` revert) & `gpu_worker.py` AST +
     behavioral verification confirming `capture_model()` is strictly OUTSIDE
     `_scoped_allocator_max_split`, `torch.cuda.empty_cache()` runs strictly between
     pre-capture warmup and `capture_model()`, and `VLLM_MOET_K31_VRAM_RECLAIM=0` reverts cleanly.
"""
from __future__ import annotations

import ast
import os
import py_compile
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import torch

assert not os.environ.get("CUDA_VISIBLE_DEVICES"), "Must run with CUDA_VISIBLE_DEVICES=''!"
assert not torch.cuda.is_available(), "CUDA must NOT be available in CPU-only verification!"

for p in ("/opt/vllm-moet/k31_fast_sm120", "/usr/local/lib/python3.14/dist-packages"):
    if os.path.isdir(p):
        while p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)

HERE = Path(__file__).resolve().parent
PATCHER = HERE / "patch_r17_vram_reclaim.py"
SITE_PKGS = Path("/usr/local/lib/python3.14/dist-packages")
FAST_DIR = Path("/opt/vllm-moet/k31_fast_sm120")
TRITON_MLA_PY = SITE_PKGS / "vllm" / "v1" / "attention" / "backends" / "mla" / "triton_mla.py"
TRELLIS_KV_PY = FAST_DIR / "k31_trellis_kv_sm120.py"
GPU_WORKER_PY = SITE_PKGS / "vllm" / "v1" / "worker" / "gpu_worker.py"


@contextmanager
def _env_override(**kwargs: str | None):
    saved = {k: os.environ.get(k) for k in kwargs}
    try:
        for k, v in kwargs.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _make_vllm_cfg(max_num_seqs: int, sched, num_spec_tokens: int | None = 6):
    spec_cfg = (
        SimpleNamespace(
            num_speculative_tokens=num_spec_tokens,
            max_num_new_slots_for_drafting=0,
            num_speculative_tokens_per_batch_size=sched,
        )
        if num_spec_tokens is not None or sched is not None
        else None
    )
    return SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=max_num_seqs),
        speculative_config=spec_cfg,
        model_config=SimpleNamespace(max_model_len=524288),
    )


def test_1_patcher_check_and_py_compile() -> None:
    print("\n[TEST 1] patch_r17_vram_reclaim.py --check, idempotency, & py_compile", flush=True)
    assert PATCHER.is_file(), f"Missing patcher: {PATCHER}"
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""

    # Verify --check passes after patch has been applied
    p_chk = subprocess.run(
        [sys.executable, "-B", str(PATCHER), "--check"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_chk.returncode == 0, f"--check failed (rc={p_chk.returncode}):\n{p_chk.stdout}\n{p_chk.stderr}"
    assert "PASSED" in p_chk.stdout

    # Re-applying must be an idempotent no-op (changed=False)
    p_re = subprocess.run(
        [sys.executable, "-B", str(PATCHER)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_re.returncode == 0, f"Re-apply failed:\n{p_re.stdout}\n{p_re.stderr}"
    assert "changed=False" in p_re.stdout, f"Expected idempotent changed=False, got:\n{p_re.stdout}"

    # Verify py_compile cleanly on all 3 patched targets
    for pyf in (TRITON_MLA_PY, TRELLIS_KV_PY, GPU_WORKER_PY):
        py_compile.compile(str(pyf), doraise=True)
    print("  [PASS] --check PASSED, second apply idempotent (changed=False), py_compile clean on all 3 files!", flush=True)


def test_2_max_triton_mla_decode_rows() -> None:
    print("\n[TEST 2] _max_triton_mla_decode_rows across C=1,2,4,8, max_spec_batch=2&4, [], None", flush=True)
    from vllm.v1.attention.backends.mla.triton_mla import _max_triton_mla_decode_rows

    sched_b2 = [[1, 1, 6], [2, 2, 3], [3, 8, 0]]
    sched_b4 = [[1, 1, 6], [2, 2, 3], [3, 4, 1], [5, 8, 0]]

    # max_spec_batch = 2 across C=1, 2, 4, 8
    expected_b2_r6 = {1: 6, 2: 12, 4: 12, 8: 12}
    expected_b2_r7 = {1: 7, 2: 14, 4: 14, 8: 14}
    for c in (1, 2, 4, 8):
        cfg = _make_vllm_cfg(c, sched_b2)
        assert _max_triton_mla_decode_rows(cfg, 6) == expected_b2_r6[c], f"b2 r6 C={c}"
        assert _max_triton_mla_decode_rows(cfg, 7) == expected_b2_r7[c], f"b2 r7 C={c}"

    # max_spec_batch = 4 across C=1, 2, 4, 8
    expected_b4_r6 = {1: 6, 2: 12, 4: 24, 8: 24}
    expected_b4_r7 = {1: 7, 2: 14, 4: 28, 8: 28}
    for c in (1, 2, 4, 8):
        cfg = _make_vllm_cfg(c, sched_b4)
        assert _max_triton_mla_decode_rows(cfg, 6) == expected_b4_r6[c], f"b4 r6 C={c}"
        assert _max_triton_mla_decode_rows(cfg, 7) == expected_b4_r7[c], f"b4 r7 C={c}"

    # Empty schedule [] -> falls back to max_num_seqs * per_req_rows
    for c in (1, 2, 4, 8):
        cfg_empty = _make_vllm_cfg(c, [])
        assert _max_triton_mla_decode_rows(cfg_empty, 6) == c * 6
        assert _max_triton_mla_decode_rows(cfg_empty, 7) == c * 7

    # None schedule & None speculative_config -> falls back to max_num_seqs * per_req_rows
    for c in (1, 2, 4, 8):
        cfg_none = _make_vllm_cfg(c, None, num_spec_tokens=6)
        cfg_nospec = _make_vllm_cfg(c, None, num_spec_tokens=None)
        assert _max_triton_mla_decode_rows(cfg_none, 6) == c * 6
        assert _max_triton_mla_decode_rows(cfg_none, 7) == c * 7
        assert _max_triton_mla_decode_rows(cfg_nospec, 7) == c * 7

    # All-zero schedule [[1, 8, 0]] -> max_spec_b=0 -> clamps to 1 * per_req_rows
    cfg_zero = _make_vllm_cfg(8, [[1, 8, 0]])
    assert _max_triton_mla_decode_rows(cfg_zero, 7) == 7
    assert _max_triton_mla_decode_rows(cfg_zero, None) == 1

    print("  [PASS] _max_triton_mla_decode_rows exact across C=1,2,4,8, max_spec_batch=2&4, [], None & all-zero!", flush=True)


def test_3_mla_decode_scratch_flat_sizing() -> None:
    print("\n[TEST 3] _DevState.mla_decode_scratch flat sizing & contiguous views across (48,1),(6,376),(12,376),(24,376)", flush=True)
    import k31_trellis_kv_sm120 as t4

    assert Path(t4.__file__).resolve() == TRELLIS_KV_PY.resolve(), (
        f"Imported wrong k31_trellis_kv_sm120: {t4.__file__} != {TRELLIS_KV_PY}"
    )

    def _make_cpu_state() -> t4._DevState:
        st = object.__new__(t4._DevState)
        st.device = torch.device("cpu")
        st.mla_mid_o = None
        st.mla_mid_lse = None
        return st

    H = 12
    # --- r17 flat mode (default VLLM_MOET_K31_VRAM_RECLAIM=1) ---
    with _env_override(VLLM_MOET_K31_VRAM_RECLAIM="1"):
        st = _make_cpu_state()

        # 1) _warmup_kernels: (B=48, H=12, splits=1) -> cap_bs = max(48, 12*376) = 4512
        mid_o_1, mid_lse_1 = st.mla_decode_scratch(48, H, 1)
        assert mid_o_1.shape == (48, H, 1, 512) and mid_o_1.is_contiguous()
        assert mid_lse_1.shape == (48, H, 1) and mid_lse_1.is_contiguous()
        assert mid_o_1.stride() == (H * 1 * 512, 1 * 512, 512, 1)
        assert mid_lse_1.stride() == (H * 1, 1, 1)
        assert st.mla_mid_o.numel() == 4512 * H * 512
        assert st.mla_mid_lse.numel() == 4512 * H
        total_r17_bytes = (st.mla_mid_o.numel() + st.mla_mid_lse.numel()) * 4
        assert total_r17_bytes == 4512 * H * 513 * 4 == 111_103_488  # 105.96 MiB / 111.10 MB
        base_o_ptr = st.mla_mid_o.data_ptr()
        base_lse_ptr = st.mla_mid_lse.data_ptr()

        # 2) Live C=1 at 512K: (B=6, H=12, splits=376) -> ZERO reallocation!
        mid_o_2, mid_lse_2 = st.mla_decode_scratch(6, H, 376)
        assert mid_o_2.shape == (6, H, 376, 512) and mid_o_2.is_contiguous()
        assert mid_lse_2.shape == (6, H, 376) and mid_lse_2.is_contiguous()
        assert mid_o_2.stride() == (H * 376 * 512, 376 * 512, 512, 1)
        assert mid_lse_2.stride() == (H * 376, 376, 1)
        assert st.mla_mid_o.data_ptr() == base_o_ptr, "Unexpected realloc on (6, 376)!"
        assert st.mla_mid_lse.data_ptr() == base_lse_ptr

        # 3) Live C=2 at 512K: (B=12, H=12, splits=376) -> exact fit, ZERO reallocation!
        mid_o_3, mid_lse_3 = st.mla_decode_scratch(12, H, 376)
        assert mid_o_3.shape == (12, H, 376, 512) and mid_o_3.is_contiguous()
        assert mid_lse_3.shape == (12, H, 376) and mid_lse_3.is_contiguous()
        assert mid_o_3.stride() == (H * 376 * 512, 376 * 512, 512, 1)
        assert mid_lse_3.stride() == (H * 376, 376, 1)
        assert st.mla_mid_o.data_ptr() == base_o_ptr, "Unexpected realloc on (12, 376)!"
        assert st.mla_mid_lse.data_ptr() == base_lse_ptr

        # Verify disjoint non-overlapping contiguous storage & exact roundtrip write/read
        mid_o_3.fill_(1.5)
        mid_lse_3.fill_(-2.25)
        assert float(mid_o_3[-1, -1, -1, -1].item()) == 1.5
        assert float(mid_lse_3[-1, -1, -1].item()) == -2.25

        # 4) Dynamic growth outside capture: (B=24, H=12, splits=376) -> grows cleanly to 24*376=9024!
        mid_o_4, mid_lse_4 = st.mla_decode_scratch(24, H, 376)
        assert mid_o_4.shape == (24, H, 376, 512) and mid_o_4.is_contiguous()
        assert mid_lse_4.shape == (24, H, 376) and mid_lse_4.is_contiguous()
        assert mid_o_4.stride() == (H * 376 * 512, 376 * 512, 512, 1)
        assert mid_lse_4.stride() == (H * 376, 376, 1)
        assert st.mla_mid_o.numel() == 24 * 376 * H * 512
        assert st.mla_mid_lse.numel() == 24 * 376 * H

    # --- r16 revert mode (VLLM_MOET_K31_VRAM_RECLAIM=0) ---
    with _env_override(VLLM_MOET_K31_VRAM_RECLAIM="0"):
        st_r16 = _make_cpu_state()
        st_r16.mla_decode_scratch(48, H, 1)
        total_r16_bytes = (st_r16.mla_mid_o.numel() + st_r16.mla_mid_lse.numel()) * 4
        assert total_r16_bytes == 48 * 128 * H * 513 * 4 == 151_289_856  # 144.28 MiB / 151.29 MB
        saved_mib = (total_r16_bytes - total_r17_bytes) / (1024**2)
        assert abs(saved_mib - 38.3247) < 0.01

    print(
        f"  [PASS] Flat scratch verified: 144.28 MiB (r16) -> 105.96 MiB (r17), +{saved_mib:.2f} MiB reclaimed, "
        "0-realloc across (48,1)->(6,376)->(12,376), clean growth on (24,376), exact contiguous views!",
        flush=True,
    )


def test_4_triton_mla_workspace_and_gpu_worker_ast() -> None:
    print("\n[TEST 4] triton_mla skip/cap + lazy chunked_prefill_ws & gpu_worker.py AST + runtime guard", flush=True)
    import vllm.v1.attention.backends.mla.triton_mla as tmla

    # --- 4A: TritonMLAImpl.reserve_workspace skip/cap & revert ---
    recorded_reserves: list[tuple] = []
    orig_reserve = tmla._reserve_attn_logits_workspace
    orig_t4 = tmla._k31_t4
    try:
        def _fake_reserve(vllm_config, max_decode_rows, q_num_heads, kv_lora_rank, sliding_window=None):
            recorded_reserves.append((max_decode_rows, q_num_heads, kv_lora_rank, sliding_window))

        tmla._reserve_attn_logits_workspace = _fake_reserve

        fake_impl = object.__new__(tmla.TritonMLAImpl)
        fake_impl._vllm_config = _make_vllm_cfg(8, [[1, 1, 6], [2, 2, 3], [3, 8, 0]], num_spec_tokens=6)
        fake_impl.num_heads = 12
        fake_impl.dcp_world_size = 1
        fake_impl.kv_lora_rank = 512
        fake_impl.qk_rope_head_dim = 64
        fake_impl.decode_sliding_window = None

        # Case 1: RECLAIM=1 & DRAFT_TRELLIS_KV=True & kv_lora_rank=512 -> SKIPPED (0 bytes!)
        tmla._k31_t4 = SimpleNamespace(DRAFT_TRELLIS_KV=True, ROW_BYTES=400)
        with _env_override(VLLM_MOET_K31_VRAM_RECLAIM="1"):
            recorded_reserves.clear()
            fake_impl.reserve_workspace()
            assert recorded_reserves == [], f"Expected skip under DRAFT_TRELLIS_KV=1, got {recorded_reserves}"

        # Case 2: RECLAIM=1 & DRAFT_TRELLIS_KV=False -> CAPPED to 2 * 7 = 14 rows (not 8 * 7 = 56!)
        tmla._k31_t4 = SimpleNamespace(DRAFT_TRELLIS_KV=False, ROW_BYTES=400)
        with _env_override(VLLM_MOET_K31_VRAM_RECLAIM="1"):
            recorded_reserves.clear()
            fake_impl.reserve_workspace()
            assert recorded_reserves == [(14, 12, 512, None)], f"Expected capped 14 rows, got {recorded_reserves}"

        # Case 3: RECLAIM=0 -> REVERTS to r16 (8 * 7 = 56 rows even when DRAFT_TRELLIS_KV=True!)
        tmla._k31_t4 = SimpleNamespace(DRAFT_TRELLIS_KV=True, ROW_BYTES=400)
        with _env_override(VLLM_MOET_K31_VRAM_RECLAIM="0"):
            recorded_reserves.clear()
            fake_impl.reserve_workspace()
            assert recorded_reserves == [(56, 12, 512, None)], f"Expected r16 56 rows on RECLAIM=0, got {recorded_reserves}"

        # --- 4B: TritonMLAImpl.register_decode_warmup row cap & revert ---
        warmup_calls: list[tuple[int, int, int]] = []
        fake_state = SimpleNamespace(
            mla_decode_scratch=lambda b, h, s: warmup_calls.append((b, h, s))
        )
        tmla._k31_t4 = SimpleNamespace(
            DRAFT_TRELLIS_KV=True, ROW_BYTES=400, _state=lambda _dev: fake_state
        )
        fake_kv = torch.empty((1, 64, 400), dtype=torch.uint8)

        with _env_override(VLLM_MOET_K31_VRAM_RECLAIM="1"):
            warmup_calls.clear()
            fake_impl.register_decode_warmup(fake_kv, "fp8")
            assert warmup_calls == [(12, 12, 376)], f"Expected 12 rows (defuses 565 MiB bomb!), got {warmup_calls}"

        with _env_override(VLLM_MOET_K31_VRAM_RECLAIM="0"):
            warmup_calls.clear()
            fake_impl.register_decode_warmup(fake_kv, "fp8")
            assert warmup_calls == [(64, 12, 376)], f"Expected r16 64 rows on RECLAIM=0, got {warmup_calls}"

        # --- 4C: TritonMLAMetadataBuilder.__init__ skip + +72 MiB lazy chunked_prefill_workspace ---
        orig_super_init = tmla.MLACommonMetadataBuilder.__init__
        orig_super_build = tmla.MLACommonMetadataBuilder.build
        orig_get_layers = tmla.get_layers_from_vllm_config
        try:
            def _mock_super_init(self, kv_cache_spec, layer_names, vllm_config, device):
                self.kv_cache_spec = kv_cache_spec
                self.vllm_config = vllm_config
                self.device = device
                self.dcp_world_size = getattr(kv_cache_spec, "dcp_world_size", 1)
                self.num_heads = 12
                self.mla_dims = SimpleNamespace(kv_lora_rank=512, qk_rope_head_dim=64)
                self.reorder_batch_threshold = 7
                self.use_pcp = False
                # Small proxy tensor representing the 65536x576 bf16 (72 MiB) chunked prefill workspace
                self.chunked_prefill_workspace = torch.empty((16, 576), dtype=torch.bfloat16, device=device)

            def _mock_super_build(self, common_prefix_len, common_attn_metadata, fast_build=False):
                return self.chunked_prefill_workspace

            tmla.MLACommonMetadataBuilder.__init__ = _mock_super_init
            tmla.MLACommonMetadataBuilder.build = _mock_super_build
            tmla.get_layers_from_vllm_config = lambda *_a, **_kw: {}

            cfg_c8 = _make_vllm_cfg(8, [[1, 1, 6], [2, 2, 3], [3, 8, 0]])
            t4_spec = SimpleNamespace(state_content_bytes=400, dcp_world_size=1)
            non_t4_spec = SimpleNamespace(state_content_bytes=656, dcp_world_size=1)
            t4_dcp_spec = SimpleNamespace(state_content_bytes=400, dcp_world_size=8)

            # 1) DSpark Trellis-4, DCP=1, RECLAIM=1 -> skips attn_logits AND frees chunked_prefill_workspace!
            tmla._k31_t4 = SimpleNamespace(DRAFT_TRELLIS_KV=True, ROW_BYTES=400)
            with _env_override(VLLM_MOET_K31_VRAM_RECLAIM="1"):
                recorded_reserves.clear()
                b_t4 = tmla.TritonMLAMetadataBuilder(t4_spec, ["l0"], cfg_c8, torch.device("cpu"))
                assert recorded_reserves == [], "Builder must skip attn_logits for DSpark Trellis-4!"
                assert b_t4.chunked_prefill_workspace is None, "Builder must free chunked_prefill_workspace (+72 MiB)!"
                assert b_t4._lazy_chunked_prefill_ws_spec == ((16, 576), torch.bfloat16)

                # Uniform causal decode (6 tokens x 2 reqs) -> chunked_prefill_workspace STAYS None!
                cam_dec = SimpleNamespace(
                    causal=True,
                    max_query_len=6,
                    query_start_loc_cpu=torch.tensor([0, 6, 12, 12], dtype=torch.int32),
                )
                ws_after_dec = b_t4.build(0, cam_dec)
                assert ws_after_dec is None and b_t4.chunked_prefill_workspace is None

                # Non-causal decode -> chunked_prefill_workspace STAYS None!
                cam_nc = SimpleNamespace(
                    causal=False,
                    max_query_len=6,
                    query_start_loc_cpu=torch.tensor([0, 6, 12], dtype=torch.int32),
                )
                assert b_t4.build(0, cam_nc) is None and b_t4.chunked_prefill_workspace is None

                # Hypothetical prefill (max_query_len=16 > threshold=7) -> lazily materializes safely!
                cam_pf = SimpleNamespace(
                    causal=True,
                    max_query_len=16,
                    query_start_loc_cpu=torch.tensor([0, 16], dtype=torch.int32),
                )
                ws_after_pf = b_t4.build(0, cam_pf)
                assert ws_after_pf is not None and tuple(ws_after_pf.shape) == (16, 576)

            # 2) Non-Trellis MLA layer (state_content_bytes=656) -> keeps chunked_prefill_workspace & caps attn_logits to 14 rows!
            with _env_override(VLLM_MOET_K31_VRAM_RECLAIM="1"):
                recorded_reserves.clear()
                b_nt = tmla.TritonMLAMetadataBuilder(non_t4_spec, ["l0"], cfg_c8, torch.device("cpu"))
                assert recorded_reserves == [(14, 12, 512, None)]
                assert b_nt.chunked_prefill_workspace is not None

            # 3) Trellis-4 with dcp_world_size > 1 -> skips attn_logits, keeps chunked_prefill_workspace (DCP guard!)
            with _env_override(VLLM_MOET_K31_VRAM_RECLAIM="1"):
                recorded_reserves.clear()
                b_dcp = tmla.TritonMLAMetadataBuilder(t4_dcp_spec, ["l0"], cfg_c8, torch.device("cpu"))
                assert recorded_reserves == []
                assert b_dcp.chunked_prefill_workspace is not None

            # 4) RECLAIM=0 -> keeps chunked_prefill_workspace & reserves full 56 rows (100% r16 revert!)
            with _env_override(VLLM_MOET_K31_VRAM_RECLAIM="0"):
                recorded_reserves.clear()
                b_rev = tmla.TritonMLAMetadataBuilder(t4_spec, ["l0"], cfg_c8, torch.device("cpu"))
                assert recorded_reserves == [(56, 12, 512, None)]
                assert b_rev.chunked_prefill_workspace is not None
        finally:
            tmla.MLACommonMetadataBuilder.__init__ = orig_super_init
            tmla.MLACommonMetadataBuilder.build = orig_super_build
            tmla.get_layers_from_vllm_config = orig_get_layers
    finally:
        tmla._reserve_attn_logits_workspace = orig_reserve
        tmla._k31_t4 = orig_t4

    # --- 4D: gpu_worker.py AST verification ---
    gw_src = GPU_WORKER_PY.read_text(encoding="utf-8")
    tree = ast.parse(gw_src, filename=str(GPU_WORKER_PY))

    compile_fn: ast.FunctionDef | None = None
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "_compile_or_warm_up_model":
            compile_fn = node
            break
    assert compile_fn is not None, "Missing _compile_or_warm_up_model in gpu_worker.py!"

    def _call_names(subtree: ast.AST) -> set[str]:
        names: set[str] = set()
        for n in ast.walk(subtree):
            if isinstance(n, ast.Call):
                if isinstance(n.func, ast.Name):
                    names.add(n.func.id)
                elif isinstance(n.func, ast.Attribute):
                    names.add(n.func.attr)
        return names

    # Locate the `_warmup_split_ctx` assignment, its `with _warmup_split_ctx:` block,
    # the post-warmup `empty_cache()` guard, and `capture_model()` in top-level statements of `_compile_or_warm_up_model`.
    split_assign_idx = -1
    split_with_idx = -1
    empty_cache_idx = -1
    capture_idx = -1

    for idx, stmt in enumerate(compile_fn.body):
        calls = _call_names(stmt)
        if "_scoped_allocator_max_split" in calls:
            split_assign_idx = idx
        if (
            isinstance(stmt, ast.With)
            and any(
                isinstance(item.context_expr, ast.Name)
                and item.context_expr.id == "_warmup_split_ctx"
                for item in stmt.items
            )
        ):
            split_with_idx = idx
        if "empty_cache" in calls and split_with_idx != -1 and idx > split_with_idx and empty_cache_idx == -1:
            empty_cache_idx = idx
        if "capture_model" in calls:
            capture_idx = idx

    assert split_assign_idx != -1, "Missing _scoped_allocator_max_split setup in _compile_or_warm_up_model!"
    assert split_with_idx > split_assign_idx, "Missing `with _warmup_split_ctx:` block!"
    assert empty_cache_idx > split_with_idx, "Missing torch.cuda.empty_cache() right after warmup block!"
    assert capture_idx > empty_cache_idx, "capture_model() must run strictly AFTER empty_cache()!"

    with_node = compile_fn.body[split_with_idx]
    with_calls = _call_names(with_node)
    assert "kernel_warmup" in with_calls, "kernel_warmup must be inside _warmup_split_ctx!"
    assert "warmup_kernels" in with_calls, "warmup_kernels must be inside _warmup_split_ctx!"
    assert "run_kv_cache_sizing_warmup" not in with_calls, "CRITICAL: run_kv_cache_sizing_warmup MUST be outside max_split=21 to avoid inflating res_growth!"
    assert "capture_model" not in with_calls, "CRITICAL: capture_model() MUST be strictly OUTSIDE _scoped_allocator_max_split!"
    assert "_get_cudagraph_capture_context" not in with_calls, "CRITICAL: cudagraph capture context must be outside _scoped_allocator_max_split!"

    # Also confirm VLLM_MOET_K31_VRAM_RECLAIM gate is present in _compile_or_warm_up_model
    fn_src = ast.get_source_segment(gw_src, compile_fn) or ""
    assert "VLLM_MOET_K31_VRAM_RECLAIM" in fn_src
    assert "_MAX_SPLIT_SIZE_MB" in fn_src
    assert "torch.cuda.empty_cache()" in fn_src

    # --- 4E: Runtime behavioral trace of patched Worker._compile_or_warm_up_model ---
    import vllm.v1.worker.gpu_worker as gw

    events: list[str] = []

    class _FakeWorker:
        def __init__(self):
            self.device = torch.device("cpu")
            self.cache_config = SimpleNamespace(
                enable_extensible_kv_cache=True,
                kv_cache_memory_bytes=1,
            )
            self.compilation_config = SimpleNamespace(
                mode=gw.CompilationMode.NONE,
                backend="eager",
                compilation_time=0.0,
                encoder_compilation_time=0.0,
            )
            self.vllm_config = SimpleNamespace(
                compilation_config=self.compilation_config,
                kernel_config=SimpleNamespace(enable_jit_warmup=True),
            )
            self.model_config = SimpleNamespace(enforce_eager=False, seed=0)
            self.parallel_config = SimpleNamespace(data_parallel_index=0)
            self.scheduler_config = SimpleNamespace(max_num_seqs=8, max_num_batched_tokens=4608)
            self.randomize_dummy_inputs = False
            self.init_free_memory = 0
            self.requested_memory = 0
            self.model_runner = SimpleNamespace(
                lora_config=None,
                is_pooling_model=True,
                extensible_kv_cache=SimpleNamespace(
                    min_committed_blocks=1,
                    commit=lambda *_a, **_kw: events.append("kv_commit"),
                    record_transient_peak=lambda: events.append("record_transient_peak"),
                ),
                block_tables=SimpleNamespace(clear_input_block_tables=lambda: None),
                maybe_remove_all_loras=lambda _cfg: None,
                capture_model=lambda: (events.append("capture_model") or 0),
            )

        @contextmanager
        def _scoped_allocator_max_split(self, max_split_size_mb: int):
            events.append(f"enter_max_split:{max_split_size_mb}")
            try:
                yield
            finally:
                events.append("exit_max_split")

        @contextmanager
        def _get_cudagraph_capture_context(self):
            events.append("enter_cg_ctx")
            try:
                yield
            finally:
                events.append("exit_cg_ctx")

        def execute_model(self, *_a, **_kw):
            return None

        def sample_tokens(self, *_a, **_kw):
            return None

        def _maybe_activate_jit_monitor(self):
            return None

    orig_reset_peak = torch.accelerator.reset_peak_memory_stats
    orig_kw = gw.kernel_warmup
    orig_wk = gw.warmup_kernels
    orig_sz = gw.run_kv_cache_sizing_warmup
    orig_empty = torch.cuda.empty_cache
    orig_is_cuda_alike = gw.current_platform.is_cuda_alike
    orig_is_rocm = gw.current_platform.is_rocm
    orig_set_seed = gw.set_random_seed
    orig_freeze = gw.freeze_gc_heap
    orig_gc_cb = gw.maybe_attach_gc_debug_callback
    orig_sync_chk = gw.enable_gpu_sync_check
    orig_min_ranks = gw._min_across_ranks
    orig_measure = gw.measure_kv_cache_blocks
    try:
        torch.accelerator.reset_peak_memory_stats = lambda _dev: None
        gw.kernel_warmup = lambda _w: events.append("kernel_warmup")
        gw.warmup_kernels = lambda *_a, **_kw: events.append("warmup_kernels")
        gw.run_kv_cache_sizing_warmup = lambda *_a, **_kw: events.append("run_kv_cache_sizing_warmup")
        torch.cuda.empty_cache = lambda: events.append("empty_cache")
        gw.current_platform.is_cuda_alike = lambda: True
        gw.current_platform.is_rocm = lambda: False
        gw.set_random_seed = lambda *_a, **_kw: None
        gw.freeze_gc_heap = lambda: None
        gw.maybe_attach_gc_debug_callback = lambda: None
        gw.enable_gpu_sync_check = lambda: None
        gw._min_across_ranks = lambda x: x
        gw.measure_kv_cache_blocks = lambda *_a, **_kw: 100

        # Case 1: VLLM_MOET_K31_VRAM_RECLAIM=1 -> max_split(21) wraps warmup ONLY, empty_cache runs, THEN capture_model!
        with _env_override(VLLM_MOET_K31_VRAM_RECLAIM="1"):
            events.clear()
            gw.Worker._compile_or_warm_up_model(_FakeWorker())
            i_enter = events.index(f"enter_max_split:{gw._MAX_SPLIT_SIZE_MB}")
            i_kw = events.index("kernel_warmup")
            i_wk = events.index("warmup_kernels")
            i_sz = events.index("run_kv_cache_sizing_warmup")
            i_exit = events.index("exit_max_split")
            i_ec = events.index("empty_cache")
            i_cg = events.index("capture_model")
            assert i_enter < i_kw < i_wk < i_exit < i_ec < i_sz < i_cg, f"Wrong event order: {events}"

        # Case 2: VLLM_MOET_K31_VRAM_RECLAIM=0 -> 100% r16 revert (no max_split, no extra empty_cache)
        with _env_override(VLLM_MOET_K31_VRAM_RECLAIM="0"):
            events.clear()
            gw.Worker._compile_or_warm_up_model(_FakeWorker())
            assert not any(e.startswith("enter_max_split") for e in events), f"RECLAIM=0 entered max_split: {events}"
            assert "empty_cache" not in events, f"RECLAIM=0 called extra empty_cache: {events}"
            assert "warmup_kernels" in events and "capture_model" in events
    finally:
        torch.accelerator.reset_peak_memory_stats = orig_reset_peak
        gw.kernel_warmup = orig_kw
        gw.warmup_kernels = orig_wk
        gw.run_kv_cache_sizing_warmup = orig_sz
        torch.cuda.empty_cache = orig_empty
        gw.current_platform.is_cuda_alike = orig_is_cuda_alike
        gw.current_platform.is_rocm = orig_is_rocm
        gw.set_random_seed = orig_set_seed
        gw.freeze_gc_heap = orig_freeze
        gw.maybe_attach_gc_debug_callback = orig_gc_cb
        gw.enable_gpu_sync_check = orig_sync_chk
        gw._min_across_ranks = orig_min_ranks
        gw.measure_kv_cache_blocks = orig_measure

    print(
        "  [PASS] triton_mla skip/cap/lazy-prefill/revert + gpu_worker.py AST & runtime trace "
        "(warmup inside _scoped_allocator_max_split(21), empty_cache() right after, capture_model() strictly OUTSIDE) ALL PASS!",
        flush=True,
    )


def main() -> int:
    print("=" * 78, flush=True)
    print("  K3.1 r17 VRAM RECLAIM — 100% CPU-ONLY VERIFICATION SUITE", flush=True)
    print("=" * 78, flush=True)
    test_1_patcher_check_and_py_compile()
    test_2_max_triton_mla_decode_rows()
    test_3_mla_decode_scratch_flat_sizing()
    test_4_triton_mla_workspace_and_gpu_worker_ast()
    print("\n" + "=" * 78, flush=True)
    print("  ALL 4/4 r17 VRAM RECLAIM CPU-ONLY TESTS PASSED (ZERO GPU TOUCHED)", flush=True)
    print("=" * 78, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
