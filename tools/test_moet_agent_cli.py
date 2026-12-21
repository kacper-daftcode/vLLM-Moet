#!/usr/bin/env python3
"""CPU-only unit tests for tools/moet_preflight.py and tools/moet_verify.py."""
from __future__ import annotations

import http.server
import json
import os
import sys
import threading
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "tools"))

import moet_preflight  # noqa: E402
import moet_verify  # noqa: E402


class _MockOpenAIHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:
        return

    def do_GET(self) -> None:
        if self.path == "/health":
            self.send_response(200)
            self.end_headers()
            return
        if self.path == "/v1/models":
            body = json.dumps({"data": [{"id": "glm-5.3"}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(404)
        self.end_headers()

    def do_POST(self) -> None:
        if self.path == "/v1/chat/completions":
            n = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(n)
            body = json.dumps({
                "usage": {"completion_tokens": 64},
                "choices": [{"message": {"content": "def binary_search(arr, target):\n    return 0\nassert True"}}],
            }).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(404)
        self.end_headers()


class TestMoetAgentCli(unittest.TestCase):
    def test_preflight_pass_4x_pro6000(self):
        cat = moet_preflight.load_catalog()
        rec = next(r for r in cat["recipes"] if r["id"] == "glm53-exl3-4xpro6000")
        gpus = {
            "ok": True,
            "driver": "610.43.02",
            "gpus": [
                {"index": str(i), "name": "RTX PRO 6000", "total_mib": 97887, "used_mib": 12, "free": True}
                for i in range(4)
            ],
        }
        res = moet_preflight.evaluate_recipe(
            rec,
            disk_path="/srv",
            gpu_info=gpus,
            p2p_info={"checked": True, "ok": True, "detail": "all target pairs OK"},
            ram_gib=512,
            disk_gb=800,
            cpu_flags=set(),
            tools_info={"docker": True, "hf": True},
        )
        self.assertEqual(res["status"], "PASS")
        self.assertEqual(res["recommended_gpus"], "0,1,2,3")

    def test_preflight_flags_missing_p2p_and_avx512(self):
        cat = moet_preflight.load_catalog()
        rec = next(r for r in cat["recipes"] if r["id"] == "deepseek-v41-hybrid-5090")
        gpus = {
            "ok": True,
            "driver": "610.43.02",
            "gpus": [
                {"index": str(i), "name": "RTX 5090", "total_mib": 32607, "used_mib": 4, "free": True}
                for i in range(4)
            ],
        }
        res = moet_preflight.evaluate_recipe(
            rec,
            disk_path="/srv",
            gpu_info=gpus,
            p2p_info={"checked": True, "ok": False, "detail": "GPU0-GPU1:CNS"},
            ram_gib=256,
            disk_gb=1200,
            cpu_flags={"avx512vnni"},
            tools_info={"docker": True, "hf": True},
        )
        self.assertEqual(res["status"], "FAIL")
        by_name = {c["name"]: c for c in res["checks"]}
        self.assertEqual(by_name["pcie_p2p"]["status"], "FAIL")
        self.assertIn("rtx-p2p", by_name["pcie_p2p"]["detail"])
        self.assertEqual(by_name["cpu_avx512"]["status"], "FAIL")

    def test_preflight_reads_avx512_flags_as_cpuinfo_spells_them(self):
        cat = moet_preflight.load_catalog()
        rec = next(r for r in cat["recipes"] if r["id"] == "deepseek-v41-hybrid-5090")
        gpus = {
            "ok": True,
            "driver": "610.43.02",
            "gpus": [
                {"index": str(i), "name": "RTX 5090", "total_mib": 32607, "used_mib": 4, "free": True}
                for i in range(4)
            ],
        }
        res = moet_preflight.evaluate_recipe(
            rec,
            disk_path="/srv",
            gpu_info=gpus,
            p2p_info={"checked": True, "ok": True, "detail": "all target pairs OK"},
            ram_gib=512,
            disk_gb=1200,
            cpu_flags={"avx512f", "avx512_bf16", "avx512vbmi", "avx512_vnni"},  # a Zen 4/5 or SPR line
            tools_info={"docker": True, "hf": True},
        )
        by_name = {c["name"]: c for c in res["checks"]}
        self.assertEqual(by_name["cpu_avx512"]["status"], "PASS")

    def test_preflight_names_the_image_to_run(self):
        docker = {"ghcr_image": "ghcr.io/o/r:t1", "local_tag": "r-local:t1", "dockerfile": "Dockerfile.r", "launcher": "run.sh"}
        self.assertEqual(moet_preflight.recipe_image({"docker": docker}), ("ghcr.io/o/r:t1", True))
        self.assertEqual(moet_preflight.recipe_image({"docker": {**docker, "ghcr_published": False}}), ("r-local:t1", False))

    def test_verify_against_mock_openai_server(self):
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockOpenAIHandler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            res = moet_verify.verify_server("glm53-exl3-4xpro6000", f"http://127.0.0.1:{port}")
            self.assertEqual(res["status"], "PASS", res)
            self.assertEqual(res["model"], "glm-5.3")
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
