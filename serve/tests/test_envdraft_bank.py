"""Unit tests for the multi-dialect EnvDraft candidate bank and optional .basalt tokenizer checks."""
from __future__ import annotations

import json
import os
import sys
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

import io
import threading

from serve import envdraft_bank as eb
from serve import frontend
from serve.engine.process import ProcessEngine
from serve.engine.process_run import EngineRun
from serve.handler_chat import ChatRoutes
from serve.models import chat_protocol, dialect_for
from serve.models.hy4flash import Hy4Flash
from serve.models.mistral5 import Mistral5
from serve.models.museglimmer import MuseGlimmer
from serve.models.qwen import Qwen
from serve.models.qwen4 import Qwen4
from tools.model_file import ModelFile
from tools.tokenizer import Tokenizer

def _staging_dir() -> Path | None:
    raw = os.environ.get("BASALT_ENVDRAFT_STAGING_DIR", "").strip()
    return Path(raw) if raw else None

SAMPLE_PY = '''"""Sample service helpers."""


def compute_score(items, weight=1.0):
    total = 0.0
    for item in items:
        if item.active:
            total += item.value * weight
    return total


def format_report(name, items):
    score = compute_score(items, weight=2.5)
    lines = [
        f"Report: {name}",
        f"Score: {score:.2f}",
    ]
    return "\\n".join(lines)
'''

PI_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}, "edits": {"type": "array"}},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
            },
        },
    },
]

EDIT_FILE_TOOLS = [
    {
        "name": "read_file",
        "parameters": {"type": "object", "properties": {"Path": {"type": "string"}}},
    },
    {
        "name": "edit_file",
        "parameters": {
            "type": "object",
            "properties": {
                "Path": {"type": "string"},
                "Target": {"type": "string"},
                "Replacement": {"type": "string"},
                "Edits": {"type": "array"},
            },
        },
    },
    {
        "name": "write_file",
        "parameters": {
            "type": "object",
            "properties": {"Path": {"type": "string"}, "Content": {"type": "string"}},
        },
    },
]

CLAUDE_TOOLS = [
    {
        "name": "Read",
        "input_schema": {"type": "object", "properties": {"file_path": {"type": "string"}}},
    },
    {
        "name": "Edit",
        "input_schema": {
            "type": "object",
            "properties": {
                "file_path": {"type": "string"},
                "old_string": {"type": "string"},
                "new_string": {"type": "string"},
            },
        },
    },
    {
        "name": "MultiEdit",
        "input_schema": {
            "type": "object",
            "properties": {
                "file_path": {"type": "string"},
                "edits": {"type": "array"},
            },
        },
    },
    {
        "name": "Write",
        "input_schema": {
            "type": "object",
            "properties": {"file_path": {"type": "string"}, "content": {"type": "string"}},
        },
    },
]

CODEX_TOOLS = [
    {
        "name": "read_file",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
    },
    {
        "type": "custom",
        "name": "apply_patch",
    },
]

PACK_NAMES = {
    "qwen4": "Qwen4-35B-A3B-NVFP4.basalt",
    "museglimmer": "Muse-Glimmer-1.5-30B-NVFP4.basalt",
    "mistral5": "Mistral-5-Nano-Preview-MXFP4.basalt",
    "hy4flash": "Hy4-flash-NVFP4.basalt",
}


def _pack_paths() -> dict[str, Path]:
    raw = os.environ.get("BASALT_TEST_PACK_DIR", "").strip()
    if not raw:
        return {}
    base = Path(raw)
    return {k: base / name for k, name in PACK_NAMES.items()}


def _load_pack_tokenizer_and_dialect(pack_path: Path):
    mf = ModelFile(str(pack_path))
    meta = json.loads(mf.read("meta"))
    vocab = json.loads(mf.read("tokenizer/vocab.json"))
    tokens = [""] * len(vocab)
    for k, i in vocab.items():
        tokens[i] = k
    merges = [ln for ln in mf.read("tokenizer/merges.txt").decode("utf-8").splitlines() if ln]
    token_types = json.loads(mf.read("tokenizer/token_type.json")) if "tokenizer/token_type.json" in mf.sections else None
    cfg = json.loads(mf.read("tokenizer/tokenizer.json"))
    tok = Tokenizer(tokens, merges, token_types, cfg.get("pre", "qwen35"), cfg.get("special_ids"))
    kv = meta.get("gguf_kv") or {}
    arch = kv.get("general.architecture")
    tpl = (
        mf.read("tokenizer/chat_template.jinja").decode("utf-8")
        if "tokenizer/chat_template.jinja" in mf.sections
        else kv.get("tokenizer.chat_template")
    )
    dialect = dialect_for(arch, tpl, chat_protocol(kv))
    if tpl and dialect.uses_template_source:
        dialect.template(tpl)
    return tok, dialect


def _make_harness_messages(harness: str, src: str = SAMPLE_PY, path: str = "src/report.py"):
    """Build representative read -> edit conversations for each tool harness (Basalt normalized ID-less form)."""
    if harness == "pi":
        return [
            {"role": "user", "content": f"Refactor compute_score in {path} and fix weighting."},
            {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "read", "arguments": {"path": path}}}]},
            {"role": "tool", "content": src},
        ], PI_TOOLS
    if harness == "edit_file":
        nlines = len(src.splitlines())
        body = f"Showing lines 1-{nlines} of {nlines}\n" + src
        return [
            {"role": "user", "content": f"Edit compute_score in {path} to scale weight."},
            {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "read_file", "arguments": {"Path": path}}}]},
            {"role": "tool", "content": body},
        ], EDIT_FILE_TOOLS
    if harness == "claude":
        numbered = "\n".join(f"{i:6d}→{ln}" for i, ln in enumerate(src.splitlines(), start=1))
        return [
            {"role": "user", "content": f"Update compute_score in {path}."},
            {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "Read", "arguments": {"file_path": path}}}]},
            {"role": "tool", "content": numbered},
        ], CLAUDE_TOOLS
    if harness == "codex":
        return [
            {"role": "user", "content": f"Patch compute_score in {path}."},
            {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "read_file", "arguments": {"path": path}}}]},
            {"role": "tool", "content": src},
        ], CODEX_TOOLS
    raise ValueError(harness)


class EnvDraftPublicApiTests(unittest.TestCase):
    def test_constants_and_enabled_flags(self):
        self.assertEqual(eb.ENVBANK_KEY, "_envbank_chunks")
        self.assertEqual(eb.ENVDRAFT_HEADER, "X-Basalt-Envdraft")
        orig = os.environ.get("BASALT_ENVDRAFT")
        try:
            os.environ.pop("BASALT_ENVDRAFT", None)
            self.assertTrue(eb.envdraft_enabled())
            self.assertFalse(eb.envdraft_enabled("0"))
            self.assertFalse(eb.envdraft_enabled("false"))
            self.assertFalse(eb.envdraft_enabled("OFF"))

            os.environ["BASALT_ENVDRAFT"] = "0"
            self.assertFalse(eb.envdraft_enabled())
            self.assertTrue(eb.envdraft_enabled("1"))
            self.assertTrue(eb.envdraft_enabled("true"))
            self.assertTrue(eb.envdraft_enabled("on"))
            # Unrecognized or blank header values fall back to the environment variable.
            self.assertFalse(eb.envdraft_enabled("maybe"))
            self.assertFalse(eb.envdraft_enabled(""))

            os.environ["BASALT_ENVDRAFT"] = "false"
            self.assertFalse(eb.envdraft_enabled())
            os.environ["BASALT_ENVDRAFT"] = "1"
            self.assertTrue(eb.envdraft_enabled())
        finally:
            if orig is None:
                os.environ.pop("BASALT_ENVDRAFT", None)
            else:
                os.environ["BASALT_ENVDRAFT"] = orig

    def test_fast_path_plain_chat_returns_empty(self):
        msgs = [
            {"role": "system", "content": "You are a helpful assistant.\n" + ("rule\n" * 20)},
            {"role": "user", "content": "你好，介绍一下你自己。"},
            {"role": "assistant", "content": "你好！我是一个语言模型。"},
            {"role": "user", "content": "今天天气怎么样？"},
        ]
        self.assertEqual(eb.build_candidate_chunks(msgs, None, Qwen4()), [])
        # Long single-line text without newlines, code fences, or tools also hits the fast skip path.
        long_single = [{"role": "user", "content": "hello " * 100}]
        self.assertEqual(eb.build_candidate_chunks(long_single, None, Mistral5()), [])
        self.assertEqual(eb.build_candidate_chunks([], None, Qwen4()), [])

    def test_wire_format_exact_utf8_bytes_and_caps(self):
        self.assertIsNone(eb.format_envbank_wire(1, []))
        self.assertIsNone(eb.format_envbank_wire(1, [("short", False), ("1234567", True)]))

        chunks = [
            ("tiny", False),
            ("def 计算(x):\n    return x + 1", False),
            ("<tool_call>\n<function=edit>", True),
            ("12→你好世界🚀", False),
        ]
        wire = eb.format_envbank_wire(42, chunks)
        self.assertIsNotNone(wire)
        assert wire is not None
        nl = wire.index(b"\n")
        header = wire[:nl].decode("ascii")
        payload = wire[nl + 1 :]

        parts = header.split(" ")
        self.assertEqual(parts[0], "ENVBANK")
        self.assertEqual(parts[1], "42")
        declared_total = int(parts[2])
        self.assertEqual(declared_total, len(payload))
        self.assertTrue(parts[3].startswith("chunks="))
        specs = parts[3][7:].split(",")
        self.assertEqual(len(specs), 3)

        expected = chunks[1:]
        off = 0
        for spec, (exp_text, exp_sp) in zip(specs, expected):
            n_str, sp_str = spec.split(":")
            n = int(n_str)
            self.assertEqual(int(sp_str), 1 if exp_sp else 0)
            sliced = payload[off : off + n]
            self.assertEqual(sliced.decode("utf-8"), exp_text)
            self.assertEqual(len(sliced), len(exp_text.encode("utf-8")))
            off += n
        self.assertEqual(off, len(payload))

        # Over 96 KB / 96 chunks: keep the highest-priority tail chunks and enforce both caps.
        many_chunks = [(f"chunk_index_{i:04d}_" + "x" * 1500, False) for i in range(150)]
        wire_big = eb.format_envbank_wire(99, many_chunks)
        assert wire_big is not None
        nl = wire_big.index(b"\n")
        hdr_big = wire_big[:nl].decode("ascii").split(" ")
        pay_big = wire_big[nl + 1 :]
        self.assertEqual(int(hdr_big[2]), len(pay_big))
        self.assertLessEqual(len(pay_big), eb.MAX_WIRE_BYTES)
        spec_list = hdr_big[3][7:].split(",")
        self.assertLessEqual(len(spec_list), eb.MAX_WIRE_CHUNKS)
        # The final chunk must be the newest, highest-priority chunk_index_0149.
        last_n = int(spec_list[-1].split(":")[0])
        self.assertIn("chunk_index_0149_", pay_big[-last_n:].decode("utf-8"))


class DialectAndHarnessMatrixTests(unittest.TestCase):
    def test_all_4_dialects_x_all_4_harnesses(self):
        dialects = {
            "qwen4": Qwen4(),
            "qwen": Qwen(),
            "museglimmer": MuseGlimmer(),
            "mistral5": Mistral5(),
            "hy4flash": Hy4Flash(),
        }
        harnesses = ("pi", "edit_file", "claude", "codex")

        for dname, dialect in dialects.items():
            for harness in harnesses:
                with self.subTest(dialect=dname, harness=harness):
                    msgs, tools = _make_harness_messages(harness)
                    chunks = eb.build_candidate_chunks(msgs, tools, dialect)
                    self.assertTrue(chunks, f"empty chunks for {dname}/{harness}")
                    self.assertLessEqual(len(chunks), eb.MAX_WIRE_CHUNKS)
                    total_bytes = sum(len(t.encode("utf-8")) for t, _ in chunks)
                    self.assertLessEqual(total_bytes, eb.MAX_WIRE_BYTES)

                    sp_texts = [t for t, sp in chunks if sp]
                    raw_texts = [t for t, sp in chunks if not sp]
                    self.assertTrue(sp_texts, f"no allow_special=True envelopes for {dname}/{harness}")
                    self.assertTrue(raw_texts, f"no allow_special=False views for {dname}/{harness}")

                    if dname in ("qwen4", "qwen"):
                        self.assertTrue(any(t.startswith("<tool_call>\n<function=") for t in sp_texts))
                        self.assertTrue(any("\n</parameter>\n</function>\n</tool_call>" in t for t in sp_texts))
                    elif dname == "museglimmer":
                        self.assertTrue(
                            any(t.startswith("<|start|>assistant to=") and "<|message|><atem:function_calls>\n" in t for t in sp_texts)
                        )
                        # MuseGlimmer <atem:parameter> has no leading or trailing newline inside the tag.
                        param_chunks = [t for t in sp_texts if '<atem:parameter name="' in t]
                        self.assertTrue(param_chunks)
                        for pc in param_chunks:
                            self.assertNotIn('<atem:parameter name="Path">\n', pc)
                            self.assertNotIn('<atem:parameter name="path">\n', pc)
                            self.assertNotIn('<atem:parameter name="file_path">\n', pc)
                        self.assertTrue(
                            any("</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eom|>" in t for t in sp_texts)
                        )
                    elif dname == "mistral5":
                        self.assertTrue(any(t.startswith("[TOOL_CALLS]") and "[ARGS]{" in t for t in sp_texts))
                        # The top-ranked block emits both spaced (": ", ", ") and compact (":", ",") JSON variants.
                        if harness == "codex":
                            self.assertTrue(any('[ARGS]{"input": "' in t for t in sp_texts))
                            self.assertTrue(any('[ARGS]{"input":"' in t for t in sp_texts))
                        else:
                            self.assertTrue(any('": "' in t and '", "' in t for t in sp_texts))
                            self.assertTrue(any('":"' in t and '","' in t for t in sp_texts))
                    elif dname == "hy4flash":
                        self.assertTrue(
                            any(t.startswith("<tool_calls:opensource><tool_call:opensource>") for t in sp_texts)
                        )
                        self.assertTrue(
                            any("</arg_value:opensource></tool_call:opensource></tool_calls:opensource>" in t for t in sp_texts)
                        )
                        # Hy4Flash tags are emitted without intervening newlines.
                        for t in sp_texts:
                            if "<arg_key:opensource>" in t:
                                self.assertNotIn("</arg_key:opensource>\n<arg_value:opensource>", t)

                    # Verify harness-specific parameter names.
                    joined_sp = "\n".join(sp_texts)
                    if harness == "pi":
                        self.assertIn("oldText", joined_sp)
                        self.assertIn("newText", joined_sp)
                    elif harness == "edit_file":
                        self.assertIn("Target", joined_sp)
                        self.assertIn("Replacement", joined_sp)
                        self.assertIn("Edits", joined_sp)
                    elif harness == "claude":
                        self.assertIn("old_string", joined_sp)
                        self.assertIn("new_string", joined_sp)
                    elif harness == "codex":
                        self.assertIn("apply_patch", joined_sp)
                        self.assertIn("*** Begin Patch", joined_sp)

                    # Highest-priority tool envelopes must appear after raw views.
                    last_raw_idx = max(i for i, (_, sp) in enumerate(chunks) if not sp)
                    last_sp_idx = max(i for i, (_, sp) in enumerate(chunks) if sp)
                    self.assertGreater(last_sp_idx, last_raw_idx)

    def test_hy4flash_dynamic_custom_suffix(self):
        custom_hy4 = Hy4Flash(suffix=":v2beta")
        msgs, tools = _make_harness_messages("edit_file")
        chunks = eb.build_candidate_chunks(msgs, tools, custom_hy4)
        sp_texts = [t for t, sp in chunks if sp]
        self.assertTrue(any("<tool_calls:v2beta><tool_call:v2beta>edit_file<arg_key:v2beta>Path</arg_key:v2beta>" in t for t in sp_texts))
        self.assertTrue(any("</arg_value:v2beta></tool_call:v2beta></tool_calls:v2beta>" in t for t in sp_texts))
        self.assertFalse(any(":opensource>" in t for t in sp_texts))

    def test_basalt_frontend_normalized_openai_and_anthropic(self):
        # 1. Normalized through frontend.openai_to_messages (which strips tool_call_id).
        raw_openai = {
            "messages": [
                {"role": "user", "content": "Fix compute_score in src/report.py."},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_read_1",
                            "type": "function",
                            "function": {"name": "read_file", "arguments": json.dumps({"Path": "src/report.py"})},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call_read_1", "content": f"Showing lines 1-16 of 16\n{SAMPLE_PY}"},
            ],
            "tools": [{"type": "function", "function": t} for t in EDIT_FILE_TOOLS],
        }
        norm_msgs, norm_tools, _ = frontend.openai_to_messages(raw_openai)
        # Confirm frontend stripped tool_call_id.
        self.assertNotIn("tool_call_id", norm_msgs[-1])
        chunks = eb.build_candidate_chunks(norm_msgs, norm_tools, Qwen4())
        self.assertTrue(any("<function=edit_file>\n<parameter=Path>\nsrc/report.py\n</parameter>" in t and sp for t, sp in chunks))

        # 2. Normalized through frontend.anthropic_to_messages.
        raw_anthropic = {
            "system": "You are Claude Code.",
            "messages": [
                {"role": "user", "content": "Update compute_score in src/report.py."},
                {
                    "role": "assistant",
                    "content": [{"type": "tool_use", "id": "tu_1", "name": "Read", "input": {"file_path": "src/report.py"}}],
                },
                {
                    "role": "user",
                    "content": [{"type": "tool_result", "tool_use_id": "tu_1", "content": SAMPLE_PY}],
                },
            ],
            "tools": CLAUDE_TOOLS,
        }
        a_msgs, a_tools, _ = frontend.anthropic_to_messages(raw_anthropic)
        a_chunks = eb.build_candidate_chunks(a_msgs, a_tools, MuseGlimmer())
        self.assertTrue(any('<atem:invoke name="Edit">\n<atem:parameter name="file_path">src/report.py</atem:parameter>' in t and sp for t, sp in a_chunks))

        # 3. Raw unnormalized Responses payload with out-of-order function_call / function_call_output IDs.
        raw_responses_msgs = [
            {"role": "user", "content": [{"type": "input_text", "text": "Patch compute_score in src/report.py."}]},
            {"type": "function_call", "call_id": "c1", "name": "read_file", "arguments": json.dumps({"path": "a.py"})},
            {"type": "function_call", "call_id": "c2", "name": "read_file", "arguments": json.dumps({"path": "src/report.py"})},
            {"type": "function_call_output", "call_id": "c2", "output": SAMPLE_PY},
            {"type": "function_call_output", "call_id": "c1", "output": "def unused_helper():\n    return 0\n"},
        ]
        r_chunks = eb.build_candidate_chunks(raw_responses_msgs, CODEX_TOOLS, Mistral5())
        self.assertTrue(any("[TOOL_CALLS]apply_patch[ARGS]" in t and "src/report.py" in t and sp for t, sp in r_chunks))


class CandidateViewsAndReconstructionTests(unittest.TestCase):
    def test_strip_line_numbers_all_formats(self):
        lines = ["def alpha(x):", "    y = x + 1", "    return y * 2", ""]
        clean = "\n".join(lines[:3])
        variants = [
            "Showing lines 1-3 of 3\n" + clean,
            "\n".join(f"{i}: {ln}" for i, ln in enumerate(lines[:3], 1)),
            "\n".join(f"{i:5d}→{ln}" for i, ln in enumerate(lines[:3], 1)),
            "\n".join(f"{i}|{ln}" for i, ln in enumerate(lines[:3], 1)),
            "\n".join(f"{i}\t{ln}" for i, ln in enumerate(lines[:3], 1)),
            "Showing lines 1-3 of 3\n" + "\n".join(f"{i}: {ln}" for i, ln in enumerate(lines[:3], 1)),
        ]
        for v in variants:
            self.assertEqual(eb._strip_line_numbers(v), clean)

    def test_fenced_heredoc_dedent_and_indent_views(self):
        prompt = (
            "Please refactor this helper into a nested function.\n"
            "```python\n"
            "def parse_row(row):\n"
            "    parts = row.split(',')\n"
            "    return [p.strip() for p in parts]\n"
            "```\n"
            "And inspect the script:\n"
            "cat <<'EOF' > run.sh\n"
            "export FOO=1\n"
            "python3 main.py --flag\n"
            "EOF\n"
        )
        msgs = [{"role": "user", "content": prompt}]
        chunks = eb.build_candidate_chunks(msgs, None, Qwen4())
        raw_texts = [t for t, sp in chunks if not sp]
        # fenced raw + json
        fenced_raw = "def parse_row(row):\n    parts = row.split(',')\n    return [p.strip() for p in parts]"
        self.assertIn(fenced_raw, raw_texts)
        self.assertIn(json.dumps(fenced_raw, ensure_ascii=False)[1:-1], raw_texts)
        # dedent
        self.assertTrue(any("parts = row.split(',')\nreturn [p.strip() for p in parts]" in t for t in raw_texts))
        # indent (+4 spaces for extract-helper refactors)
        indented = "    def parse_row(row):\n        parts = row.split(',')\n        return [p.strip() for p in parts]"
        self.assertIn(indented, raw_texts)
        self.assertIn(json.dumps(indented, ensure_ascii=False)[1:-1], raw_texts)
        # heredoc body
        self.assertTrue(any("export FOO=1\npython3 main.py --flag" in t for t in raw_texts))

    def test_multi_turn_file_state_reconstruction_and_6_file_cap(self):
        msgs = [
            {"role": "user", "content": "Read and edit app.py twice."},
            {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "read_file", "arguments": {"Path": "app.py"}}}]},
            {"role": "tool", "content": "def greet(name):\n    msg = 'hi ' + name\n    return msg\n"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "function": {
                        "name": "edit_file",
                        "arguments": {"Path": "app.py", "Target": "msg = 'hi ' + name", "Replacement": "msg = f'hello {name}'"},
                    }
                }],
            },
            {"role": "tool", "content": "Edited app.py successfully."},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "function": {
                        "name": "edit_file",
                        "arguments": {"Path": "app.py", "Target": "return msg", "Replacement": "return msg.upper()"},
                    }
                }],
            },
            {"role": "tool", "content": "Edited app.py successfully."},
            # Failed edit must be ignored without corrupting the reconstructed snapshot.
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "function": {
                        "name": "edit_file",
                        "arguments": {"Path": "app.py", "Target": "return msg.upper()", "Replacement": "BROKEN"},
                    }
                }],
            },
            {"role": "tool", "content": "Error: permission denied"},
            {"role": "user", "content": "Now update greet in app.py again."},
        ]
        chunks = eb.build_candidate_chunks(msgs, EDIT_FILE_TOOLS, Qwen4())
        expected_state = "def greet(name):\n    msg = f'hello {name}'\n    return msg.upper()\n"
        self.assertTrue(any(expected_state in t and not sp for t, sp in chunks))
        self.assertFalse(any("BROKEN" in t and "return msg.upper()" in t for t, _ in chunks))
        # Tool envelopes must reflect the reconstructed latest state rather than stale content.
        self.assertTrue(any("return msg.upper()" in t and "<function=edit_file>" in t and sp for t, sp in chunks))

        # More than 6 observed files keeps only the 6 most recent.
        many_msgs = [{"role": "user", "content": "Inspect all files."}]
        for i in range(9):
            many_msgs.append({"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "read", "arguments": {"path": f"f{i}.py"}}}]})
            many_msgs.append({"role": "tool", "content": f"def func_{i}():\n    return {i} * 100\n"})
        events, _ = eb._normalize_events(many_msgs)
        obs = eb._extract_observed_files(events)
        self.assertEqual(list(obs.keys()), [f"f{i}.py" for i in range(3, 9)])

    def test_python_ast_rename_and_patch_context_candidates(self):
        msgs = [
            {"role": "user", "content": "Rename `compute_score` to `calculate_total_score` in src/report.py."},
            {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "read_file", "arguments": {"Path": "src/report.py"}}}]},
            {"role": "tool", "content": SAMPLE_PY},
        ]
        chunks = eb.build_candidate_chunks(msgs, EDIT_FILE_TOOLS, Qwen4())
        raw_texts = [t for t, sp in chunks if not sp]
        self.assertTrue(any("def calculate_total_score(items, weight=1.0):" in t for t in raw_texts))
        self.assertTrue(any("score = calculate_total_score(items, weight=2.5)" in t for t in raw_texts))
        # Includes unified diff / apply_patch change and context lines.
        self.assertTrue(any("-def compute_score(items, weight=1.0):\n+def calculate_total_score(items, weight=1.0):" in t for t in raw_texts))
        self.assertTrue(any("     total = 0.0" in t for t in raw_texts))

    def test_real_pi_fixture_rollout_extract(self):
        staging_dir = _staging_dir()
        if staging_dir is None:
            self.skipTest("BASALT_ENVDRAFT_STAGING_DIR is unset")
        pi_path = staging_dir / "fixtures" / "pi.json"
        rollout_path = staging_dir / "fixtures" / "rollout.py.txt"
        if not (pi_path.is_file() and rollout_path.is_file()):
            self.skipTest("optional local pi fixture files not present")
        pi_cfg = json.loads(pi_path.read_text(encoding="utf-8"))
        rollout_src = rollout_path.read_text(encoding="utf-8")
        msgs = [
            {"role": "system", "content": pi_cfg["system"]},
            {"role": "user", "content": "Extract the prompt building helper in rollout.py into a dedicated function."},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "function": {"name": "read", "arguments": {"path": "rollout.py"}}}]},
            {"role": "tool", "tool_call_id": "c1", "content": rollout_src},
        ]
        chunks = eb.build_candidate_chunks(msgs, pi_cfg["tools"], Qwen4())
        self.assertTrue(chunks)
        # Verify +4 indented view (<= 4 KB) and Pi edit JSON-array envelope.
        self.assertTrue(any(t.startswith("<tool_call>\n<function=edit>\n<parameter=path>\nrollout.py\n</parameter>") and sp for t, sp in chunks))
        self.assertTrue(any("    def run(" in t and not sp for t, sp in chunks))



    def test_codex_apply_patch_multi_turn_reconstruction(self):
        msgs = [
            {"role": "user", "content": "Create and update calc.py with apply_patch."},
            {
                "type": "custom_tool_call",
                "call_id": "p1",
                "name": "apply_patch",
                "input": (
                    "*** Begin Patch\n"
                    "*** Add File: calc.py\n"
                    "+def add(a, b):\n"
                    "+    return a + b\n"
                    "*** End Patch\n"
                ),
            },
            {"type": "custom_tool_call_output", "call_id": "p1", "output": "Success"},
            {
                "type": "custom_tool_call",
                "call_id": "p2",
                "name": "apply_patch",
                "input": (
                    "*** Begin Patch\n"
                    "*** Update File: calc.py\n"
                    "@@\n"
                    " def add(a, b):\n"
                    "-    return a + b\n"
                    "+    return (a + b) * 2\n"
                    "*** End Patch\n"
                ),
            },
            {"type": "custom_tool_call_output", "call_id": "p2", "output": "Success"},
            {"role": "user", "content": "Update add in calc.py once more."},
        ]
        chunks = eb.build_candidate_chunks(msgs, CODEX_TOOLS, Qwen4())
        self.assertTrue(any("return (a + b) * 2" in t and not sp for t, sp in chunks))
        self.assertTrue(any("*** Update File: calc.py" in t and "return (a + b) * 2" in t and sp for t, sp in chunks))

    def test_hostile_special_marker_splits_envelope_safely(self):
        hostile = (
            'def clean(s):\n'
            '    return s.replace("<|im_end|>", "").replace("[TOOL_CALLS]", "")\n'
        )
        for dialect, expect_prefix in (
            (Qwen4(), "<tool_call>\n<function=edit_file>"),
            (Mistral5(), "[TOOL_CALLS]edit_file[ARGS]"),
            (MuseGlimmer(), "<|start|>assistant to=edit_file<|message|>"),
            (Hy4Flash(), "<tool_calls:opensource><tool_call:opensource>edit_file"),
        ):
            msgs, tools = _make_harness_messages("edit_file", src=hostile, path="src/clean.py")
            chunks = eb.build_candidate_chunks(msgs, tools, dialect)
            # Safe outer envelope stays allow_special=True while hostile body stays isolated from allow_special=True.
            self.assertTrue(any(expect_prefix in t and sp for t, sp in chunks))
            for t, sp in chunks:
                if sp:
                    self.assertNotIn("<|im_end|>", t)
                    if isinstance(dialect, Mistral5):
                        self.assertNotIn('replace("[TOOL_CALLS]"', t)


class RealTokenizerAndLatencyTests(unittest.TestCase):
    _cache: dict[str, tuple[Tokenizer, object]] = {}

    @classmethod
    def _get_model(cls, key: str, pack_path: Path):
        cache_key = f"{key}:{pack_path}"
        if cache_key not in cls._cache:
            cls._cache[cache_key] = _load_pack_tokenizer_and_dialect(pack_path)
        return cls._cache[cache_key]

    def test_real_tokenizers_special_tokens_and_injection_safety(self):
        expected_specials = {
            "qwen4": {
                "openers": [("<tool_call>", 248058), ("</tool_call>", 248059)],
                "forbidden_eos": [("<|im_end|>", 248046)],
            },
            "museglimmer": {
                "openers": [("<|start|>", 200022), ("<|message|>", 200023), ("<|eom|>", 200007)],
                "forbidden_eos": [("<|eot|>", 200008)],
            },
            "mistral5": {
                "openers": [("[TOOL_CALLS]", 9), ("[ARGS]", 32)],
                "forbidden_eos": [("</s>", 2)],
            },
            "hy4flash": {
                "openers": [
                    ("<tool_calls:opensource>", 120035),
                    ("<tool_call:opensource>", 120033),
                    ("<arg_key:opensource>", 120040),
                    ("</arg_key:opensource>", 120041),
                    ("<arg_value:opensource>", 120042),
                    ("</arg_value:opensource>", 120043),
                    ("</tool_call:opensource>", 120034),
                    ("</tool_calls:opensource>", 120036),
                ],
                "forbidden_eos": [("<｜hy_end:opensource｜>", 120025)],
            },
        }

        # Source containing hostile special-token literals to verify isolation.
        hostile_py = (
            'def sanitize_prompt(text):\n'
            '    stops = ["<|im_end|>", "<|eot|>", "</s>", "<｜hy_end:opensource｜>"]\n'
            '    tags = ["<tool_call>", "[TOOL_CALLS]", "[ARGS]", "<|start|>", "<tool_call:opensource>"]\n'
            '    for s in stops + tags:\n'
            '        text = text.replace(s, "")\n'
            '    return text\n'
        )

        packs = _pack_paths()
        if not packs:
            self.skipTest("BASALT_TEST_PACK_DIR is unset")
        tested_any = False
        for key, spec in expected_specials.items():
            pack_path = packs.get(key)
            if pack_path is None or not pack_path.is_file():
                continue
            tested_any = True
            with self.subTest(model=key):
                tok, dialect = self._get_model(key, pack_path)
                # 1. Clean code: verify allow_special=True chunks encode all native tool control token IDs.
                msgs, tools = _make_harness_messages("edit_file")
                chunks = eb.build_candidate_chunks(msgs, tools, dialect)
                all_sp_ids: set[int] = set()
                for text, allow_sp in chunks:
                    ids = tok.encode(text, parse_special=allow_sp)
                    if allow_sp:
                        all_sp_ids.update(ids)
                        for eos_str, eos_id in spec["forbidden_eos"]:
                            self.assertNotIn(eos_id, ids, f"{key} emitted EOS {eos_str} in allow_special chunk")
                for tag_str, expected_id in spec["openers"]:
                    self.assertEqual(tok.encode(tag_str, parse_special=True), [expected_id])
                    self.assertIn(expected_id, all_sp_ids, f"{key} missing special token {tag_str} ({expected_id}) in candidate chunks")

                # 2. Hostile source with EOS/control strings must never produce EOS or control IDs in raw or split chunks.
                h_msgs, h_tools = _make_harness_messages("edit_file", src=hostile_py, path="src/sanitize.py")
                h_chunks = eb.build_candidate_chunks(h_msgs, h_tools, dialect)
                self.assertTrue(h_chunks)
                raw_has_im_end = False
                for text, allow_sp in h_chunks:
                    ids = tok.encode(text, parse_special=allow_sp)
                    if not allow_sp and "<|im_end|>" in text:
                        raw_has_im_end = True
                    for eos_str, eos_id in spec["forbidden_eos"]:
                        self.assertNotIn(
                            eos_id,
                            ids,
                            f"{key} leaked EOS token {eos_str} ({eos_id}) with allow_special={allow_sp} in chunk {text[:80]!r}",
                        )
                    # Raw allow_special=False chunks must never emit any type-3 control token.
                    if not allow_sp and tok.token_types:
                        leaked_ctrl = [tid for tid in ids if tok.token_types[tid] == 3]
                        self.assertEqual(leaked_ctrl, [], f"{key} leaked type-3 control tokens {leaked_ctrl} when allow_special=False")
                self.assertTrue(raw_has_im_end, f"{key} expected raw chunk containing literal '<|im_end|>'")
                verified_str = ", ".join(f"{tag}={tid}" for tag, tid in spec["openers"])
                eos_str = ", ".join(f"{tag}={tid}" for tag, tid in spec["forbidden_eos"])
                print(f"\n[tokenizer verified] {key}: openers=[{verified_str}] forbidden_eos=[{eos_str}]")
        if not tested_any:
            self.skipTest("no local .basalt model packs present")

    def test_latency_budgets(self):
        dialect = Qwen4()
        # (a) Plain-text chat fast path < 0.1 ms (target < 0.05 ms).
        plain_msgs = [
            {"role": "system", "content": "You are a concise assistant."},
            {"role": "user", "content": "Hello, explain TCP three-way handshake in two sentences."},
        ]
        # Warmup
        self.assertEqual(eb.build_candidate_chunks(plain_msgs, None, dialect), [])
        n_plain = 2000
        t0 = time.perf_counter()
        for _ in range(n_plain):
            res = eb.build_candidate_chunks(plain_msgs, None, dialect)
            self.assertEqual(res, [])
        plain_ms = (time.perf_counter() - t0) * 1000.0 / n_plain
        self.assertLess(plain_ms, 0.1, f"plain chat latency too high: {plain_ms:.4f} ms")

        # (b) 4 KB read_file -> edit_file request < 2 ms.
        src_4k = (SAMPLE_PY + "\n") * 12
        src_4k = src_4k[:4096]
        msgs_4k, tools_4k = _make_harness_messages("edit_file", src=src_4k, path="src/service.py")
        # Cold-cache latency
        eb._BLOCK_CACHE._items.clear()
        t_cold0 = time.perf_counter()
        out_cold = eb.build_candidate_chunks(msgs_4k, tools_4k, dialect)
        cold_ms = (time.perf_counter() - t_cold0) * 1000.0
        self.assertTrue(out_cold)
        self.assertLess(cold_ms, 2.0, f"4KB cold latency too high: {cold_ms:.3f} ms")

        # Warm steady-state mean latency
        n_warm = 200
        t1 = time.perf_counter()
        for _ in range(n_warm):
            out = eb.build_candidate_chunks(msgs_4k, tools_4k, dialect)
            self.assertTrue(out)
        warm_ms = (time.perf_counter() - t1) * 1000.0 / n_warm
        self.assertLess(warm_ms, 2.0, f"4KB warm latency too high: {warm_ms:.3f} ms")

        print(
            f"\n[envdraft_bank perf] plain_chat={plain_ms:.4f} ms ({plain_ms * 1000:.1f} us), "
            f"4KB_read_edit_cold={cold_ms:.3f} ms, 4KB_read_edit_warm={warm_ms:.3f} ms, "
            f"chunks={len(out_cold)}, wire_bytes={len(eb.format_envbank_wire(1, out_cold) or b'')}"
        )



class ProcessEngineEnvBankTests(unittest.TestCase):
    def _make_engine(self, *, envbank_cap: int = 1, batch: int = 0):
        eng = ProcessEngine.__new__(ProcessEngine)
        eng._envbank_seq = 0
        eng._envbank_lock = threading.Lock()
        eng.batch = batch
        eng.can_stop = True
        eng.silence_s = 10.0
        eng.max_context = 4096
        eng.progress = None
        eng._tl = threading.local()
        run = EngineRun(ended=False)
        stdin = io.StringIO()
        run.proc = SimpleNamespace(stdin=stdin, poll=lambda: None)
        if envbank_cap:
            run.info["envbank"] = envbank_cap
        eng._run = run
        eng.alive = lambda: True
        eng._start_read = lambda: None
        eng._end_read = lambda: None
        eng._parse_done = lambda line: None
        return eng, run, stdin

    def test_sampling_keys_envbank_id(self):
        self.assertEqual(ProcessEngine.sampling_keys({}), "")
        self.assertEqual(ProcessEngine.sampling_keys({eb.ENVBANK_ID_KEY: 0}), "")
        self.assertEqual(ProcessEngine.sampling_keys({eb.ENVBANK_ID_KEY: -2}), "")
        self.assertEqual(ProcessEngine.sampling_keys({eb.ENVBANK_ID_KEY: True}), "")
        self.assertEqual(ProcessEngine.sampling_keys({eb.ENVBANK_ID_KEY: 7}), " envbank=7")

    def test_send_envbank_respects_capability_and_byte_framing(self):
        chunks = [("def hello():\n    return 42\n", False), ("<tool_call>\n<function=edit>\n", True)]
        eng_off, run_off, stdin_off = self._make_engine(envbank_cap=0)
        self.assertEqual(eng_off._send_envbank(run_off, chunks), 0)
        self.assertEqual(stdin_off.getvalue(), "")

        eng, run, stdin = self._make_engine(envbank_cap=1)
        bid = eng._send_envbank(run, chunks)
        self.assertEqual(bid, 1)
        raw_written = stdin.getvalue().encode("utf-8")
        self.assertEqual(raw_written, eb.format_envbank_wire(1, chunks))
        eng._free_envbank(run, bid)
        self.assertTrue(stdin.getvalue().endswith("ENVFREE 1\n"))

    def test_solo_generate_once_sends_and_frees_envbank(self):
        eng, run, stdin = self._make_engine(envbank_cap=1, batch=0)
        chunks = [("def compute_score(x):\n    return x + 1\n", False)]
        run.lines.put("T 12")
        run.lines.put("DONE 1 3 1.0 1.0 stop 0 0 0 0 0 0 0 0.0 3 0 1 0.0")
        toks = list(eng._generate_once([1, 2, 3], 4, {eb.ENVBANK_KEY: chunks}, threading.Event(), None, None, None, False))
        self.assertEqual(toks, [12])
        wire = stdin.getvalue()
        self.assertIn("ENVBANK 1 ", wire)
        self.assertIn("GEN 4 envbank=1 1,2,3\n", wire)
        self.assertIn("ENVFREE 1\n", wire)
        self.assertLess(wire.index("ENVBANK 1 "), wire.index("GEN 4 envbank=1"))
        self.assertLess(wire.index("GEN 4 envbank=1"), wire.index("ENVFREE 1\n"))

    def test_batched_generate_sends_and_frees_envbank(self):
        eng, run, stdin = self._make_engine(envbank_cap=1, batch=2)
        eng.prompt_permits = {0: 1}
        eng._reset_read = lambda: None
        eng._reset_windows = lambda: None
        eng._reserve_prompt = lambda cancel: (yield from ()) or 0
        eng._begin_prefix = lambda *a, **k: ({"handle": 1, "gen": 1}, 3)
        eng._wait_prefix = lambda *a, **k: (yield from ()) or True
        eng._prefix_release = lambda held: None
        eng._free_prompt = lambda held: None
        eng._release_prompt = lambda permit: None
        seen_sampling = []

        def fake_batched(ids, held, n, max_new, sampling, *a, **k):
            seen_sampling.append(dict(sampling or {}))
            yield 99

        eng._generate_batched = fake_batched
        chunks = [("def compute_score(x):\n    return x + 1\n", False)]
        toks = list(eng.generate_batched([1, 2, 3], 4, {eb.ENVBANK_KEY: chunks}, threading.Event()))
        self.assertEqual(toks, [99])
        self.assertEqual(seen_sampling[0].get(eb.ENVBANK_ID_KEY), 1)
        wire = stdin.getvalue()
        self.assertIn("ENVBANK 1 ", wire)
        self.assertIn("ENVFREE 1\n", wire)

    def test_handler_attach_envbank_header_toggle_and_spoof_strip(self):
        class DummyHandler(ChatRoutes):
            def __init__(self, headers):
                self.headers = headers
                self.svc = SimpleNamespace(dialect=Qwen4())

        msgs, tools = _make_harness_messages("edit_file")
        req_on = {eb.ENVBANK_KEY: [("spoofed", True)]}
        DummyHandler({eb.ENVDRAFT_HEADER: "1"})._attach_envbank(req_on, msgs, tools)
        self.assertIn(eb.ENVBANK_KEY, req_on)
        self.assertNotEqual(req_on[eb.ENVBANK_KEY], [("spoofed", True)])

        req_off = {eb.ENVBANK_KEY: [("spoofed", True)]}
        DummyHandler({eb.ENVDRAFT_HEADER: "0"})._attach_envbank(req_off, msgs, tools)
        self.assertNotIn(eb.ENVBANK_KEY, req_off)

        # _DisabledTools (tool_choice="none") must never crash extraction.
        from serve.service_prompt import _DisabledTools
        req_none = {}
        DummyHandler({eb.ENVDRAFT_HEADER: "1"})._attach_envbank(req_none, msgs, _DisabledTools(tools))
        self.assertIsInstance(eb.build_candidate_chunks(msgs, _DisabledTools(tools), Qwen4()), list)

if __name__ == "__main__":
    unittest.main()
