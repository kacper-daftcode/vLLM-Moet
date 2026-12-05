#!/usr/bin/env python3
"""CPU-only unit tests for EXL3 per-expert mixed-K checkpoint builder, loader, and slot bounds."""
from __future__ import annotations

import json
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS_DIR))

from build_exl3_mixed_ckpt import build_mixed_checkpoint


def _write_safetensors(path: Path, tensors: dict[str, tuple[str, list[int], bytes]]) -> None:
    hdr = {}
    body = bytearray()
    for name, (dtype, shape, raw) in tensors.items():
        o0 = len(body)
        body.extend(raw)
        hdr[name] = {"dtype": dtype, "shape": shape, "data_offsets": [o0, len(body)]}
    hbytes = json.dumps(hdr).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hbytes)))
        f.write(hbytes)
        f.write(body)


def _make_fake_ckpt(root: Path, layers_k: dict[int, int], E: int = 4, H: int = 128, I: int = 128, tag: int = 1) -> None:
    root.mkdir(parents=True, exist_ok=True)
    wm = {}
    for L, K in layers_k.items():
        shard = f"model-L{L:02d}.safetensors"
        tensors = {}
        for e in range(E):
            for proj, (r0, r1) in (("gate_proj", (H, I)), ("up_proj", (H, I)), ("down_proj", (I, H))):
                p = f"model.layers.{L}.mlp.experts.{e}.{proj}"
                tr_shape = [r0 // 16, r1 // 16, 16 * K]
                tr_n = (r0 // 16) * (r1 // 16) * 16 * K
                # Distinct pattern encodes (tag, L, e, K)
                tr_val = ((tag * 1000 + L * 10 + e) & 0x7FFF)
                tensors[f"{p}.trellis"] = ("I16", tr_shape, struct.pack("<h", tr_val) * tr_n)
                tensors[f"{p}.suh"] = ("F16", [r0], b"\x00\x3c" * r0)
                tensors[f"{p}.svh"] = ("F16", [r1], b"\x00\x3c" * r1)
                tensors[f"{p}.mul1"] = ("I32", [], struct.pack("<I", 0x83DCD12D))
                for part in ("trellis", "suh", "svh", "mul1"):
                    wm[f"{p}.{part}"] = shard
        _write_safetensors(root / shard, tensors)
    (root / "config.json").write_text('{"model_type": "glm4_moe"}\n')
    (root / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": wm}, indent=2))


class TestExl3MixedCkpt(unittest.TestCase):
    def test_frozen_308_map_integrity(self):
        m = json.loads((TOOLS_DIR / "glm53_exl3_3.08_k4_map.json").read_text())
        self.assertEqual(m["schema"], 1)
        self.assertEqual(m["total_k4_trunk"], 1536)
        self.assertEqual(m["draft_layer"], 78)
        self.assertEqual(m["draft_bits"], 4)
        k4 = m["k4_experts"]
        self.assertEqual(len(k4), 75)
        self.assertEqual(sum(len(v) for v in k4.values()), 1536)
        for L in range(3, 78):
            es = k4[str(L)]
            self.assertEqual(es, sorted(set(es)))
            self.assertTrue(all(0 <= e < 256 for e in es))

    def test_slot_cap_tight_never_overflows(self):
        # Pure Python check mirroring exl3_tier.slot_cap / slot_cap_tight (avoids requiring torch in CI)
        def slot_cap(tokens: int, topk: int, reach: int) -> int:
            pairs = tokens * topk
            u = min(pairs, reach)
            return u + (pairs - u) // 8

        def slot_cap_tight(tokens: int, topk: int, reach: int) -> int:
            if reach <= 0:
                return 0
            return min(slot_cap(tokens, topk, reach), reach * ((tokens + 7) // 8))

        for T in (1, 4, 8, 9, 16, 32, 64, 128, 256):
            for reach in (1, 3, 12, 21, 45, 211, 255):
                cap = slot_cap_tight(T, 8, reach)
                # Worst-case distribution of <= min(T*8, T*reach) pairs across <= reach experts (each <= T):
                # Maximizing sum ceil(c_i / 8) puts 1 item in as many experts as possible, then groups of 8.
                budget = min(T * 8, T * reach)
                used = 0
                rem = budget
                if rem > 0:
                    u = min(reach, rem)
                    used += u
                    rem -= u
                    # Each expert can take at most T - 1 more items, yielding floor((T-1)/8) extra slots each
                    max_extra_per = (T - 1) // 8
                    used += min(u * max_extra_per, rem // 8)
                self.assertGreaterEqual(cap, used, f"T={T} reach={reach} cap={cap} < worst={used}")

    def test_build_and_load_mixed_checkpoint(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Base: L3=K3, L4=K4 (like 3.24 having K3 in L3-49 and K4 in L50-67), L5=draft K4
            _make_fake_ckpt(root / "base", {3: 3, 4: 4, 5: 4}, E=4, tag=1)
            _make_fake_ckpt(root / "k3", {3: 3, 4: 3, 5: 4}, E=4, tag=2)
            _make_fake_ckpt(root / "k4", {3: 4, 4: 4, 5: 4}, E=4, tag=3)

            alloc = {
                "schema": 1,
                "name": "test-mixed",
                "model_layers_trunk": [3, 4],
                "draft_layer": 5,
                "draft_bits": 4,
                "default_bits": 3,
                "num_experts_per_layer": 4,
                "k4_experts": {"3": [1], "4": [2, 3]},
            }
            map_path = root / "map.json"
            map_path.write_text(json.dumps(alloc))
            out_dir = root / "out"
            meta = build_mixed_checkpoint(root / "base", root / "k3", root / "k4", map_path, out_dir, verify=True)

            self.assertEqual(meta["total_k4_trunk"], 3)
            # L3: e0,e2,e3 stay K3 (base); e1 upgraded to K4 (k4)
            # L4: e2,e3 stay K4 (base); e0,e1 downgraded to K3 (k3)
            self.assertEqual(meta["expert_source_counts"], {"base": 5, "k3": 2, "k4": 1})

            try:
                import numpy  # noqa: F401
            except ImportError:
                return

            from exl3_ckpt import Exl3Checkpoint, model_bytes

            ck = Exl3Checkpoint(str(out_dir))
            try:
                m3 = ck.layer_meta(3)
                self.assertEqual(m3["expert_bits"], (3, 4, 3, 3))
                self.assertEqual(m3["bits_set"], (3, 4))
                self.assertEqual(m3["bits"], 34)
                self.assertTrue(m3["is_mixed"])
                self.assertEqual(m3["counts_by_k"], {3: 3, 4: 1})

                m4 = ck.layer_meta(4)
                self.assertEqual(m4["expert_bits"], (3, 3, 4, 4))
                self.assertTrue(m4["is_mixed"])

                m5 = ck.layer_meta(5)
                self.assertEqual(m5["bits"], 4)
                self.assertFalse(m5["is_mixed"])

                # Check source byte provenance via distinct tag values
                self.assertEqual(int(ck.expert_numpy(3, 0)["g"].flat[0]), 1030)  # base tag=1
                self.assertEqual(int(ck.expert_numpy(3, 1)["g"].flat[0]), 3031)  # k4 tag=3
                self.assertEqual(int(ck.expert_numpy(4, 0)["g"].flat[0]), 2040)  # k3 tag=2
                self.assertEqual(int(ck.expert_numpy(4, 2)["g"].flat[0]), 1042)  # base tag=1

                tr, sc = model_bytes(ck)
                self.assertGreater(tr, 0)
                self.assertGreater(sc, 0)

                try:
                    import ctypes
                    import torch
                except ImportError:
                    return

                from exl3_ckpt import Exl3Arena, Exl3LayerStore

                # Compare arena-backed store against legacy store byte-for-byte via ptab addresses
                arena = Exl3Arena(device="cpu", slab_bytes=262144, align=256)
                for layer_id in (3, 4, 5):
                    for owned in (None, [0, 1], [1, 2]):
                        ref = Exl3LayerStore(ck, layer_id, device="cpu", tp=1, rank=0, experts=owned, workers=2)
                        packed = Exl3LayerStore(
                            ck, layer_id, device="cpu", tp=1, rank=0, experts=owned, workers=2, arena=arena
                        )
                        self.assertEqual(packed.nbytes, ref.nbytes)
                        self.assertEqual(packed.bits, ref.bits)
                        self.assertEqual(packed.bits_set, ref.bits_set)
                        self.assertEqual(packed.counts_by_k, ref.counts_by_k)
                        self.assertTrue(torch.equal(packed.expert_bits_dev, ref.expert_bits_dev))
                        if ref.x4c_perm is None:
                            self.assertIsNone(packed.x4c_perm)
                        else:
                            self.assertTrue(torch.equal(packed.x4c_perm, ref.x4c_perm))
                            self.assertTrue(torch.equal(packed.x4c_inv_perm, ref.x4c_inv_perm))

                        # Byte-exact check of every pointer in ptab[0..8, e]
                        H, I = ref.H, ref.I
                        for e in range(ref.E):
                            b = int(ref.expert_bits_dev[e].item())
                            tr_nb = (H // 16) * (I // 16) * 16 * b * 2
                            row_nbytes = (tr_nb, tr_nb, H * 2, H * 2, I * 2, I * 2, tr_nb, I * 2, H * 2)
                            for r, nb in enumerate(row_nbytes):
                                p_ref = int(ref.ptab[r, e].item())
                                p_pak = int(packed.ptab[r, e].item())
                                if r in (0, 1, 6):
                                    self.assertEqual(p_pak % 16, 0)
                                b_ref = ctypes.string_at(p_ref, nb)
                                b_pak = ctypes.string_at(p_pak, nb)
                                self.assertEqual(b_pak, b_ref, f"mismatch L={layer_id} e={e} row={r}")
                self.assertGreater(arena.num_slabs, 0)
                self.assertGreaterEqual(arena.reserved_bytes, arena.logical_bytes)
            finally:
                ck.close()


if __name__ == "__main__":
    unittest.main()
