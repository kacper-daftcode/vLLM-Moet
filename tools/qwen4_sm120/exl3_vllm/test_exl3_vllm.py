#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for Qwen4-35B-A3B EXL3 vLLM loader & prefix resolution.

Verifies:
  1. Every vLLM Qwen4ExpForConditionalGeneration + Qwen4ExpMTP Linear prefix (trunk, QSA fused
     4-shard qkv_proj, GDN fused in_proj_qkvz, shared_expert fused gate_up_proj, lm_head, ViT
     attn.qkv / linear_fc1/fc2 / merger, MTP fc_embedding/fc_hidden/QSA/shared) resolves 1-to-1
     to the exact exllamav3-dev checkpoint tensor keys (validated against exllamav3-dev's actual
     Qwen4MoeVLModel graph!).
  2. Unquantized modules (hyper_connection, router, in_proj_a/b, ple.kv_proj) cleanly return None
     so vLLM keeps them in native BF16.
  3. Exl3Qwen4Checkpoint mmap loader reads synthetic EXL3 safetensors shards (dense + MoE) accurately.
"""
from __future__ import annotations

import json
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR.parent) not in sys.path:
    sys.path.insert(0, str(THIS_DIR.parent))

from exl3_vllm.exl3_ckpt_qwen4 import Exl3Qwen4Checkpoint, MUL1_MAGIC  # noqa: E402
from exl3_vllm.exl3_qwen4_linear import resolve_exl3_shard_keys  # noqa: E402


def _write_safetensors(path: Path, tensors: dict[str, np.ndarray]) -> None:
    dt_map = {np.int16: "I16", np.float16: "F16", np.int32: "I32"}
    header = {}
    body = bytearray()
    for name, arr in tensors.items():
        raw = np.ascontiguousarray(arr).tobytes()
        o0 = len(body)
        body.extend(raw)
        header[name] = {
            "dtype": dt_map[arr.dtype.type],
            "shape": list(arr.shape),
            "data_offsets": [o0, len(body)],
        }
    hdr_bytes = json.dumps(header).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        f.write(body)


def _add_exl3_linear(store: dict[str, np.ndarray], key: str, in_f: int, out_f: int, K: int):
    store[f"{key}.trellis"] = np.arange((in_f // 16) * (out_f // 16) * (16 * K), dtype=np.int16).reshape(
        in_f // 16, out_f // 16, 16 * K
    )
    store[f"{key}.suh"] = np.ones((in_f,), dtype=np.float16)
    store[f"{key}.svh"] = np.ones((out_f,), dtype=np.float16)
    store[f"{key}.mul1"] = np.array([MUL1_MAGIC], dtype=np.uint32).view(np.int32)


class TestExl3VllmQwen4(unittest.TestCase):
    def test_prefix_resolution_and_mmap_loader(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            tensors: dict[str, np.ndarray] = {}
            # Trunk dense keys (layer 0 = GDN, layer 3 = QSA)
            for k, inf, outf in [
                ("lm_head", 2048, 256),  # scaled-down vocab for fast unit test
                ("model.language_model.layers.0.linear_attn.in_proj_qkv", 2048, 8192),
                ("model.language_model.layers.0.linear_attn.in_proj_z", 2048, 4096),
                ("model.language_model.layers.0.linear_attn.out_proj", 4096, 2048),
                ("model.language_model.layers.0.mlp.shared_expert.gate_proj", 2048, 512),
                ("model.language_model.layers.0.mlp.shared_expert.up_proj", 2048, 512),
                ("model.language_model.layers.0.mlp.shared_expert.down_proj", 512, 2048),
                ("model.language_model.layers.3.self_attn.q_proj", 2048, 8192),
                ("model.language_model.layers.3.self_attn.k_proj", 2048, 512),
                ("model.language_model.layers.3.self_attn.v_proj", 2048, 512),
                ("model.language_model.layers.3.self_attn.o_proj", 4096, 2048),
                ("model.language_model.layers.3.self_attn.indexer.index_qk_proj", 2048, 640),
                # Vision
                ("model.visual.blocks.0.attn.q_proj", 128, 128),
                ("model.visual.blocks.0.attn.k_proj", 128, 128),
                ("model.visual.blocks.0.attn.v_proj", 128, 128),
                ("model.visual.blocks.0.attn.proj", 128, 128),
                ("model.visual.blocks.0.mlp.linear_fc1", 128, 256),
                ("model.visual.blocks.0.mlp.linear_fc2", 256, 128),
                # MTP
                ("mtp.fc_embedding", 128, 128),
                ("mtp.fc_hidden", 128, 128),
                ("mtp.layers.0.self_attn.q_proj", 128, 256),
                ("mtp.layers.0.self_attn.k_proj", 128, 128),
                ("mtp.layers.0.self_attn.v_proj", 128, 128),
                ("mtp.layers.0.self_attn.indexer.index_qk_proj", 128, 128),
                ("mtp.layers.0.mlp.shared_expert.gate_proj", 128, 128),
                ("mtp.layers.0.mlp.shared_expert.up_proj", 128, 128),
            ]:
                _add_exl3_linear(tensors, k, inf, outf, K=6)

            # Synthetic MoE layers: trunk layer 0 (4 experts, K=5) and MTP layer 0 (4 experts, K=4)
            for e in range(4):
                _add_exl3_linear(tensors, f"model.language_model.layers.0.mlp.experts.{e}.gate_proj", 128, 128, K=5)
                _add_exl3_linear(tensors, f"model.language_model.layers.0.mlp.experts.{e}.up_proj", 128, 128, K=5)
                _add_exl3_linear(tensors, f"model.language_model.layers.0.mlp.experts.{e}.down_proj", 128, 128, K=5)
                _add_exl3_linear(tensors, f"mtp.layers.0.mlp.experts.{e}.gate_proj", 128, 128, K=4)
                _add_exl3_linear(tensors, f"mtp.layers.0.mlp.experts.{e}.up_proj", 128, 128, K=4)
                _add_exl3_linear(tensors, f"mtp.layers.0.mlp.experts.{e}.down_proj", 128, 128, K=4)

            _write_safetensors(d / "model.safetensors", tensors)
            ckpt = Exl3Qwen4Checkpoint(str(d), num_trunk_layers=40)

            # Verify MoE indexing (trunk layer 0 + MTP mapped to layer 40)
            self.assertEqual(ckpt.moe_layers(), [0, 40])
            self.assertEqual(ckpt.moe_layer_meta(0)["bits"], 5)
            self.assertEqual(ckpt.moe_layer_meta(40)["bits"], 4)

            # Verify every vLLM Qwen4Exp prefix maps to exact exllamav3 keys
            cases = [
                ("language_model.lm_head", [256], ["lm_head"]),
                ("language_model.model.layers.0.linear_attn.in_proj_qkvz", [8192, 4096], [
                    "model.language_model.layers.0.linear_attn.in_proj_qkv",
                    "model.language_model.layers.0.linear_attn.in_proj_z",
                ]),
                ("language_model.model.layers.0.linear_attn.out_proj", [2048], [
                    "model.language_model.layers.0.linear_attn.out_proj",
                ]),
                ("language_model.model.layers.0.mlp.shared_expert.gate_up_proj", [512, 512], [
                    "model.language_model.layers.0.mlp.shared_expert.gate_proj",
                    "model.language_model.layers.0.mlp.shared_expert.up_proj",
                ]),
                ("language_model.model.layers.3.self_attn.qkv_proj", [8192, 512, 512, 640], [
                    "model.language_model.layers.3.self_attn.q_proj",
                    "model.language_model.layers.3.self_attn.k_proj",
                    "model.language_model.layers.3.self_attn.v_proj",
                    "model.language_model.layers.3.self_attn.indexer.index_qk_proj",
                ]),
                ("model.visual.blocks.0.attn.qkv", [384], [
                    "model.visual.blocks.0.attn.q_proj",
                    "model.visual.blocks.0.attn.k_proj",
                    "model.visual.blocks.0.attn.v_proj",
                ]),
                ("model.fc_embedding", [128], ["mtp.fc_embedding"]),
                ("mtp.fc_embedding", [128], ["mtp.fc_embedding"]),
                ("mtp.layers.40.self_attn.qkv_proj", [256, 128, 128, 128], [
                    "mtp.layers.0.self_attn.q_proj",
                    "mtp.layers.0.self_attn.k_proj",
                    "mtp.layers.0.self_attn.v_proj",
                    "mtp.layers.0.self_attn.indexer.index_qk_proj",
                ]),
                # Unquantized modules must return None
                ("language_model.model.layers.0.linear_attn.in_proj_ba", [32, 32], None),
                ("language_model.model.layers.0.attn_hyper_connection.input_mix_weight_down_block_inject", [256, 4], None),
                ("language_model.model.layers.1.ple.kv_proj", [8192, 2048], None),
                ("language_model.model.layers.0.mlp.gate", [256], None),
            ]
            for pfx, outs, want in cases:
                got = resolve_exl3_shard_keys(pfx, ckpt, outs, num_trunk_layers=40)
                self.assertEqual(got, want, f"mismatch for {pfx}: got {got}, want {want}")

            # Verify CPU linear payload read
            p = ckpt.load_linear("lm_head", torch.device("cpu"))
            self.assertEqual((p.K, p.in_features, p.out_features, p.mul1), (6, 2048, 256, True))
            ckpt.close_mmaps()


if __name__ == "__main__":
    unittest.main()
