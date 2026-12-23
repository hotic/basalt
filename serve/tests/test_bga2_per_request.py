"""Tests for per-request Beryl HTTP contract, stripping, /v1/completions, and slot isolation."""
from __future__ import annotations

import http.client
import json
import os
import tempfile
import threading
import unittest
from email.message import Message
from pathlib import Path

from serve.api.bga2 import REQUEST_KEY as BGA2_KEY, apply_request_bga2, validate_startup_env
from serve.engine.mock import MockEngine
from serve.engine.process import ProcessEngine
from serve.handler import serve
from serve import ROOT
from serve.frontend import ChatTemplate
from serve.router import Router
from serve.service import Service
from serve.util.text import ByteTokenizer


def _headers(*pairs: tuple[str, str]) -> Message:
    m = Message()
    for k, v in pairs:
        m.add_header(k, v)
    return m


class TestBga2Contract(unittest.TestCase):
    def setUp(self):
        self._env_backup = {k: os.environ.get(k) for k in (
            "BERYL_PER_REQUEST", "BERYL_MODE", "BERYL_DEFAULT_GATE", "BERYL_BGA_PATH",
            "BASALT_ABLATION_MODE", "BASALT_ABLATION_DEFAULT_GATE", "BASALT_ABLATION",
        )}
        for k in self._env_backup:
            os.environ.pop(k, None)

    def tearDown(self):
        for k, v in self._env_backup.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def test_global_mode_strips_body_and_preserves_default_on(self):
        req = {"model": "m", "messages": [], "beryl_gate": 0, "temperature": 0.0}
        gate = apply_request_bga2(req, _headers(("X-Beryl-Gate", "0")))
        self.assertIsNone(gate)
        self.assertNotIn("beryl_gate", req)
        self.assertNotIn(BGA2_KEY, req)
        self.assertEqual(ProcessEngine.sampling_keys(req), "")

    def test_per_request_opens_gate_via_header_body_or_both(self):
        os.environ["BERYL_PER_REQUEST"] = "1"
        for label, payload, hdrs in (
            ("header only", {"model": "m", "messages": []}, _headers(("X-Beryl-Gate", "1"))),
            ("body only", {"model": "m", "messages": [], "beryl_gate": 1}, _headers()),
            ("both matching", {"model": "m", "messages": [], "beryl_gate": 1}, _headers(("X-Beryl-Gate", "1"))),
        ):
            with self.subTest(label=label):
                req = dict(payload)
                gate = apply_request_bga2(req, hdrs)
                self.assertEqual(gate, 1)
                self.assertNotIn("beryl_gate", req)
                self.assertEqual(req[BGA2_KEY], 1)
                self.assertIn("bga2=1", ProcessEngine.sampling_keys(req))

    def test_per_request_default_gate_override(self):
        os.environ["BERYL_PER_REQUEST"] = "1"
        os.environ["BERYL_DEFAULT_GATE"] = "1"
        self.assertEqual(apply_request_bga2({"model": "m"}, _headers()), 1)
        self.assertEqual(apply_request_bga2({"model": "m", "beryl_gate": 0}, _headers()), 0)
        self.assertEqual(apply_request_bga2({"model": "m"}, _headers(("X-Beryl-Gate", "0"))), 0)

    def test_per_request_fail_closed_cases(self):
        os.environ["BERYL_PER_REQUEST"] = "1"
        cases = [
            ("both zero", {"beryl_gate": 0}, _headers(("X-Beryl-Gate", "0"))),
            ("missing both", {}, _headers()),
            ("mismatch 1/0", {"beryl_gate": 0}, _headers(("X-Beryl-Gate", "1"))),
            ("mismatch 0/1", {"beryl_gate": 1}, _headers(("X-Beryl-Gate", "0"))),
            ("bool True in body", {"beryl_gate": True}, _headers(("X-Beryl-Gate", "1"))),
            ("string 1 in body", {"beryl_gate": "1"}, _headers(("X-Beryl-Gate", "1"))),
            ("float 1.0 in body", {"beryl_gate": 1.0}, _headers(("X-Beryl-Gate", "1"))),
            ("header true text", {"beryl_gate": 1}, _headers(("X-Beryl-Gate", "true"))),
            ("duplicate header 1,1", {"beryl_gate": 1}, _headers(("X-Beryl-Gate", "1"), ("X-Beryl-Gate", "1"))),
            ("duplicate header 0,1", {"beryl_gate": 1}, _headers(("X-Beryl-Gate", "0"), ("X-Beryl-Gate", "1"))),
            ("comma header", {"beryl_gate": 1}, _headers(("X-Beryl-Gate", "1, 1"))),
            ("mixed vllm_xargs top", {"beryl_gate": 1, "vllm_xargs": {"bga2": 1}}, _headers(("X-Beryl-Gate", "1"))),
            ("mixed cache_salt top", {"beryl_gate": 1, "cache_salt": "x"}, _headers(("X-Beryl-Gate", "1"))),
            ("mixed bga2 top", {"beryl_gate": 1, "bga2": 1}, _headers(("X-Beryl-Gate", "1"))),
            ("mixed extra_body beryl_gate", {"beryl_gate": 1, "extra_body": {"beryl_gate": 1}}, _headers(("X-Beryl-Gate", "1"))),
            ("mixed extra_body cache_salt", {"beryl_gate": 1, "extra_body": {"cache_salt": "s"}}, _headers(("X-Beryl-Gate", "1"))),
            ("spoofed internal key", {BGA2_KEY: 1}, _headers()),
        ]
        for label, body, hdrs in cases:
            with self.subTest(label=label):
                req = json.loads(json.dumps(body))
                gate = apply_request_bga2(req, hdrs)
                self.assertEqual(gate, 0, f"{label} must fail closed to 0")
                self.assertEqual(req[BGA2_KEY], 0)
                self.assertNotIn("beryl_gate", req)
                self.assertNotIn("vllm_xargs", req)
                self.assertNotIn("cache_salt", req)
                self.assertNotIn("bga2", req)
                self.assertIn("bga2=0", ProcessEngine.sampling_keys(req))

    def test_startup_validation_fail_closed(self):
        os.environ["BERYL_PER_REQUEST"] = "1"
        with self.assertRaises(ValueError):
            validate_startup_env()
        os.environ["BERYL_BGA_PATH"] = "/nonexistent/file.bga"
        with self.assertRaises(ValueError):
            validate_startup_env()
        with tempfile.TemporaryDirectory() as td:
            bad = Path(td) / "bad.bga"
            bad.write_bytes(b"NOPE1234")
            os.environ["BERYL_BGA_PATH"] = str(bad)
            with self.assertRaises(ValueError):
                validate_startup_env()
            good = Path(td) / "good.bga"
            for magic in (b"BGA1", b"BGA2", b"BGA3", b"BGX3"):
                good.write_bytes(magic + b"\x00" * 60)
                os.environ["BERYL_BGA_PATH"] = str(good)
                validate_startup_env()

    def test_slot_owner_isolation_same_session(self):
        eng = object.__new__(ProcessEngine)
        eng.batch = 2
        eng.slot_order = [0, 1]
        eng.slot_busy = [False, False]
        eng.slot_held = [0, 0]
        eng.slot_used = [0, 1]
        eng.slot_thread = [None, None]
        eng.slot_owner = {}
        s0 = eng.pick_slot([0, 0], 100, ("s1", 0))
        self.assertEqual(s0, 0)
        eng.claim_slot(s0, ("s1", 0))
        eng.slot_held[0] = 80
        s1 = eng.pick_slot([0, 0], 100, ("s1", 1))
        self.assertEqual(s1, 1)
        eng.claim_slot(s1, ("s1", 1))
        eng.slot_held[1] = 80
        self.assertEqual(eng.pick_slot([80, 0], 100, ("s1", 0)), 0)
        self.assertEqual(eng.pick_slot([0, 80], 100, ("s1", 1)), 1)

    def test_http_chat_and_completions_propagate_bga2(self):
        os.environ["BERYL_PER_REQUEST"] = "1"
        seen = []

        class RecordingEngine(MockEngine):
            def generate(self, ids, max_new, sampling, cancel, *args, **kwargs):
                seen.append((dict(sampling or {}), kwargs.get("session")))
                return super().generate(ids, max_new, sampling, cancel, *args, **kwargs)

        tok = ByteTokenizer()
        eng = RecordingEngine(tok, "ok")
        svc = Service(eng, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"), model_name="test-model")
        httpd = serve(Router([svc]), host="127.0.0.1", port=0)
        port = httpd.server_address[1]
        t = threading.Thread(target=httpd.serve_forever, daemon=True)
        t.start()
        try:
            def post(path, payload, hdrs):
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                conn.request("POST", path, body=json.dumps(payload).encode(), headers={"Content-Type": "application/json", **hdrs})
                resp = conn.getresponse()
                data = json.loads(resp.read().decode())
                conn.close()
                return resp.status, data

            st, data = post("/v1/chat/completions",
                            {"model": "test-model", "messages": [{"role": "user", "content": "hi"}], "beryl_gate": 1},
                            {"X-Beryl-Gate": "1", "X-Session-Id": "sess-A"})
            self.assertEqual(st, 200, data)
            self.assertEqual(seen[-1][0].get(BGA2_KEY), 1)
            self.assertNotIn("beryl_gate", seen[-1][0])

            st, data = post("/v1/chat/completions",
                            {"model": "test-model", "messages": [{"role": "user", "content": "hi"}]},
                            {"X-Beryl-Gate": "0", "X-Session-Id": "sess-A"})
            self.assertEqual(st, 200, data)
            self.assertEqual(seen[-1][0].get(BGA2_KEY), 0)

            st, data = post("/v1/completions",
                            {"model": "test-model", "prompt": "Hello ", "max_tokens": 8, "beryl_gate": 1},
                            {"X-Beryl-Gate": "1"})
            self.assertEqual(st, 200, data)
            self.assertEqual(data["object"], "text_completion")
            self.assertEqual(seen[-1][0].get(BGA2_KEY), 1)
            self.assertNotIn("beryl_gate", seen[-1][0])

            st, data = post("/v1/completions",
                            {"model": "test-model", "prompt": "Hello ", "max_tokens": 8, "beryl_gate": True},
                            {"X-Beryl-Gate": "1"})
            self.assertEqual(st, 200, data)
            self.assertEqual(seen[-1][0].get(BGA2_KEY), 0)
        finally:
            httpd.shutdown()
            httpd.server_close()


if __name__ == "__main__":
    unittest.main()
