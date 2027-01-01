"""Multi-dialect speculative decoding candidate bank builder for Basalt serve/ (zero disk I/O, stdlib only).

Supports normalized Basalt Service.prepare() messages as well as raw OpenAI, Responses, and Anthropic payloads,
producing model-agnostic code views and dialect-native tool envelopes for qwen4 / qwen / museglimmer / mistral5 /
hy4flash across Pi / edit_file / Claude Code / Codex tool schemas.
"""
from __future__ import annotations

import ast
import json
import os
import posixpath
import re
import threading
from collections import OrderedDict, deque
from hashlib import blake2s
from itertools import islice
from typing import Any

ENVBANK_KEY = "_envbank_chunks"
ENVBANK_ID_KEY = "_envbank_id"
ENVDRAFT_HEADER = "X-Basalt-Envdraft"

MAX_WIRE_BYTES = 96 * 1024
MAX_WIRE_CHUNKS = 96
MIN_CHUNK_BYTES = 8

MAX_FILE_CHARS = 24_000
MAX_OBSERVED_FILES = 6
MAX_VIEW_BUDGET = 48_000
MAX_RANKED_OUT = 20_000
MAX_INDENT_BLOCK = 4_096

_FALSE_VALS = frozenset({"0", "false", "off", "no", "disable", "disabled"})
_TRUE_VALS = frozenset({"1", "true", "on", "yes", "enable", "enabled"})

WORDS_RE = re.compile(r"[a-zA-Z_]\w{2,}")
BOUNDARY_RE = re.compile(
    r"(?m)^[ \t]*(?:(?:pub(?:\([^)]*\))?|export|default|async|static|inline|virtual|override|private|protected|public)\s+)*"
    r"(?:def|class|function|interface|type|struct|enum|impl|fn|func|kernel\s+void)\s+"
)
LINE_NUM_PREFIX_RE = re.compile(r"(?m)^(?:[ \t]*\d+[ \t]*(?:→|\||\t|:(?: |$)))")
FENCED_CODE_RE = re.compile(r"```[a-zA-Z0-9_+-]*\n(.*?)```", re.DOTALL)
HEREDOC_RE = re.compile(r"""<<\s*['"]?(\w+)['"]?[^\n]*\n(.*?)^\1[ \t]*$""", re.MULTILINE | re.DOTALL)
ERROR_LINE_RE = re.compile(
    r"(?i)^(?:\[tool error\]|error\b|enoent|failed\b|permission denied|file not found)|\[showing lines|output truncated"
)
PATH_RE = re.compile(r"[\w./@+ -]+\.[a-zA-Z0-9_+-]{1,12}")
MODIFY_INTENT_RE = re.compile(
    r"\b(fix|refactor|edit|change|update|replace|patch|diff|rewrite|implement|modify|repair|extract|rename|add|remove)\b"
    r"|修改|修复|替换|实现|重写|补丁|重构|抽取|提取|改名|重命名",
    re.IGNORECASE,
)
PATCH_INTENT_RE = re.compile(
    r"\b(refactor|patch|diff|extract|rename|apply_patch|helper|rewrite)\b|重构|补丁|抽取|提取|改名|重命名",
    re.IGNORECASE,
)
RENAME_PAIR_RE = re.compile(
    r"""(?ix)
    (?:\b(?:rename|change|replace)\s+(?:function|method|class|variable|symbol|helper|def)?\s*
        [`'"]?([A-Za-z_][A-Za-z0-9_]{1,63})[`'"]?\s+(?:to|into|with|->)\s+[`'"]?([A-Za-z_][A-Za-z0-9_]{1,63})[`'"]?)
    |(?:(?:把|将)\s*[`'"]?([A-Za-z_][A-Za-z0-9_]{1,63})[`'"]?\s*(?:重命名为|改名为|改为|替换为)\s*[`'"]?([A-Za-z_][A-Za-z0-9_]{1,63})[`'"]?)
    """
)
_PY_KEYWORDS = frozenset({
    "and", "as", "assert", "async", "await", "break", "class", "continue", "def", "del",
    "elif", "else", "except", "False", "finally", "for", "from", "global", "if", "import",
    "in", "is", "lambda", "None", "nonlocal", "not", "or", "pass", "raise", "return",
    "True", "try", "while", "with", "yield", "function", "method", "variable", "symbol",
    "file", "code", "line", "block", "name", "type", "value", "string", "text",
})

_QWEN_SPECIALS = (
    "<|im_start|>", "<|im_end|>", "<|endoftext|>", "<tool_call>", "</tool_call>",
    "<think>", "</think>", "<|vision_start|>", "<|vision_end|>", "<|image_pad|>", "<|video_pad|>",
)
_MUSE_SPECIALS = ("<|", "<|begin_of_text|>", "<|end_of_text|>", "<|start|>", "<|message|>", "<|eom|>", "<|eot|>")
_MISTRAL_SPECIALS = (
    "<s>", "</s>", "[INST]", "[/INST]", "[TOOL_CALLS]", "[ARGS]", "[THINK]", "[/THINK]",
    "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]", "[TOOL_RESULTS]", "[/TOOL_RESULTS]",
    "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]", "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]", "[IMG]",
)
_HY4_DEFAULT_SUFFIX = ":opensource"


def envdraft_enabled(header_val: str | None = None) -> bool:
    """Return whether EnvDraft is enabled based on the HTTP header override and BASALT_ENVDRAFT."""
    if header_val is not None:
        val = str(header_val).strip().lower()
        if val in _FALSE_VALS:
            return False
        if val in _TRUE_VALS:
            return True
    return os.environ.get("BASALT_ENVDRAFT", "1").strip().lower() not in _FALSE_VALS


def _utf8_len(text: str) -> int:
    return len(text) if text.isascii() else len(text.encode("utf-8", "replace"))


def _json_inner(text: str) -> str:
    return json.dumps(text, ensure_ascii=False)[1:-1]


def _terms(text: str) -> frozenset[int]:
    return frozenset(hash(m[0].lower()) for m in islice(WORDS_RE.finditer(text), 256))


def _clean_path(value: Any) -> str | None:
    if not isinstance(value, str) or not 0 < len(value) <= 512:
        return None
    if any(ch in value for ch in "\r\n<>") or ".." in value.split("/"):
        return None
    norm = posixpath.normpath(value)
    return norm if PATH_RE.fullmatch(norm) else None


def _strip_line_numbers(text: str) -> str | None:
    """Strip a leading read_file summary line and common line-number prefixes (`12: `, `  12→`, `12|`, `12\t`)."""
    lines = text.splitlines()
    if not lines:
        return None
    has_header = lines[0].startswith("Showing lines ")
    body = lines[1:] if has_header else lines
    if has_header and body and body[-1] == "(no newline at end of file)":
        body = body[:-1]
    if not body:
        return None
    sample = body[:20]
    matched = sum(1 for ln in sample if LINE_NUM_PREFIX_RE.match(ln))
    if len(body) >= 3 and matched >= min(3, len(sample) * 0.6):
        return "\n".join(LINE_NUM_PREFIX_RE.sub("", ln, count=1) for ln in body)
    return "\n".join(body) if has_header else None


def _dedent_4(text: str) -> str:
    out = text[4:] if text.startswith("    ") else text
    return out.replace("\n    ", "\n")


def _indent_4(text: str) -> str:
    return "\n".join(("    " + ln if ln else "") for ln in text.splitlines())


class _BlockIndexCache:
    """LRU cache of code block boundaries keyed by content hash to avoid repeated splitting across turns."""

    def __init__(self, capacity: int = 128):
        self._cap = capacity
        self._items: OrderedDict[bytes, tuple[tuple[int, int, frozenset[int]], ...]] = OrderedDict()
        self._lock = threading.Lock()

    def index(self, text: str) -> tuple[tuple[int, int, frozenset[int]], ...]:
        key = blake2s(text.encode("utf-8", "replace"), digest_size=16).digest()
        with self._lock:
            hit = self._items.get(key)
            if hit is not None:
                self._items.move_to_end(key)
                return hit
        starts = [0] + [m.start() for m in islice(BOUNDARY_RE.finditer(text), 32) if m.start()]
        blocks = tuple((a, b, _terms(text[a:b])) for a, b in zip(starts, starts[1:] + [len(text)]))
        with self._lock:
            self._items[key] = blocks
            if len(self._items) > self._cap:
                self._items.popitem(last=False)
        return blocks


_BLOCK_CACHE = _BlockIndexCache()


def _detect_dialect(dialect: object) -> tuple[str, str]:
    """Identify a Basalt Dialect instance and return `(family, hy4_suffix)`."""
    if dialect is None:
        return "generic", _HY4_DEFAULT_SUFFIX
    if isinstance(dialect, str):
        raw = dialect.lower()
    else:
        dname = getattr(dialect, "name", None)
        raw = dname.lower() if isinstance(dname, str) and dname else f"{type(dialect).__name__} {type(dialect).__module__}".lower()
    if "qwen" in raw:
        return "qwen4", _HY4_DEFAULT_SUFFIX
    if "muse" in raw or "glimmer" in raw:
        return "museglimmer", _HY4_DEFAULT_SUFFIX
    if "mistral" in raw:
        return "mistral5", _HY4_DEFAULT_SUFFIX
    if "hy4" in raw or "hy_v4" in raw:
        tags = getattr(dialect, "tags", None)
        suffix = getattr(tags, "suffix", None) if tags is not None else None
        if not isinstance(suffix, str):
            alt = getattr(dialect, "suffix", None)
            suffix = alt if isinstance(alt, str) else _HY4_DEFAULT_SUFFIX
        return "hy4flash", suffix
    return "generic", _HY4_DEFAULT_SUFFIX


def _special_markers(family: str, hy4_suffix: str) -> tuple[str, ...]:
    if family == "qwen4":
        return _QWEN_SPECIALS
    if family == "museglimmer":
        return _MUSE_SPECIALS
    if family == "mistral5":
        return _MISTRAL_SPECIALS
    if family == "hy4flash":
        s = hy4_suffix
        return (
            "<｜", f"<think{s}>", f"</think{s}>", f"<tool_calls{s}>", f"</tool_calls{s}>",
            f"<tool_call{s}>", f"</tool_call{s}>", f"<arg_key{s}>", f"</arg_key{s}>",
            f"<arg_value{s}>", f"</arg_value{s}>", f"<tool_response{s}>", f"</tool_response{s}>",
            "<|im_end|>",
        )
    return ()


def _has_special_marker(text: str, family: str, markers: tuple[str, ...]) -> bool:
    if not text or not markers:
        return False
    if family == "mistral5":
        if "[" not in text and "<" not in text:
            return False
    elif "<" not in text:
        return False
    return any(m in text for m in markers)


def _is_plain_chat(messages: list[dict[str, Any]]) -> bool:
    """Fast-path check for short plain-text chat without tools, keeping skip latency under 0.05 ms."""
    for m in messages[-8:]:
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        if role == "system":
            continue
        if role == "tool" or m.get("tool_calls"):
            return False
        if m.get("type") in ("function_call", "function_call_output", "custom_tool_call", "custom_tool_call_output"):
            return False
        c = m.get("content")
        if isinstance(c, str):
            if "```" in c or ("\n" in c and (len(c) >= 200 or "\n    " in c or "\n\t" in c)):
                return False
        elif isinstance(c, list):
            for part in c:
                if not isinstance(part, dict):
                    continue
                if part.get("type") in ("tool_use", "tool_result"):
                    return False
                t = part.get("text")
                if isinstance(t, str) and ("```" in t or ("\n" in t and (len(t) >= 200 or "\n    " in t or "\n\t" in t))):
                    return False
    return True


def _extract_tools(tools: list[dict[str, Any]] | None) -> dict[str, dict[str, Any]]:
    """Extract tool parameter schemas from normalized Basalt, OpenAI, Anthropic, and Responses tool declarations."""
    declared: dict[str, dict[str, Any]] = {}
    if not tools or not isinstance(tools, (list, tuple)):
        return declared
    for item in tools:
        if not isinstance(item, dict):
            continue
        fn = item["function"] if isinstance(item.get("function"), dict) else item
        name = fn.get("name")
        params = fn.get("parameters") or fn.get("input_schema") or fn.get("inputSchema") or {}
        if isinstance(name, str) and name:
            props = params.get("properties") if isinstance(params, dict) else {}
            keys = list(props.keys()) if isinstance(props, dict) else []
            declared[name] = {"props": set(keys), "order": keys}
    return declared


def _parse_args_obj(raw_args: Any) -> dict[str, Any]:
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str) and raw_args and len(raw_args) <= 65536:
        try:
            parsed = json.loads(raw_args)
            if isinstance(parsed, dict):
                return parsed
        except (ValueError, RecursionError):
            if "*** " in raw_args:
                return {"input": raw_args}
    return {}


def _join_text_parts(items: Any) -> str:
    if isinstance(items, str):
        return items
    if isinstance(items, list):
        return "\n".join(p.get("text", "") for p in items if isinstance(p, dict) and isinstance(p.get("text"), str))
    return ""


def _normalize_events(messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], str]:
    """Normalize Basalt, OpenAI, Anthropic, and Responses message lists into a flat event stream."""
    events: list[dict[str, Any]] = []
    for m in messages[-32:]:
        if isinstance(m, str):
            events.append({"role": "user", "text": m})
            continue
        if not isinstance(m, dict):
            continue
        itype = m.get("type")
        if itype in ("function_call", "custom_tool_call"):
            raw_args = m.get("arguments") if itype == "function_call" else m.get("input")
            args = _parse_args_obj(raw_args)
            if not args and isinstance(raw_args, str) and raw_args:
                args = {"input": raw_args}
            events.append({"role": "tool_call", "id": m.get("call_id") or m.get("id") or "", "name": m.get("name") or "", "args": args})
            continue
        if itype in ("function_call_output", "custom_tool_call_output"):
            events.append({"role": "tool", "tool_call_id": m.get("call_id") or "", "text": _join_text_parts(m.get("output"))})
            continue

        role, content, call_id = m.get("role") or "", m.get("content"), m.get("tool_call_id") or ""
        if isinstance(content, str):
            events.append({"role": role, "text": content, "tool_call_id": call_id})
        elif isinstance(content, list):
            text_parts: list[str] = []
            for part in content:
                if isinstance(part, str):
                    text_parts.append(part)
                    continue
                if not isinstance(part, dict):
                    continue
                ptype = part.get("type")
                if ptype in ("text", "input_text", "output_text", None) and isinstance(part.get("text"), str):
                    text_parts.append(part["text"])
                elif ptype == "tool_use" and isinstance(part.get("name"), str):
                    events.append({
                        "role": "tool_call", "id": part.get("id") or "", "name": part["name"],
                        "args": part.get("input") if isinstance(part.get("input"), dict) else {},
                    })
                elif ptype == "tool_result":
                    events.append({"role": "tool", "tool_call_id": part.get("tool_use_id") or "", "text": _join_text_parts(part.get("content"))})
            if text_parts:
                events.append({"role": role, "text": "\n".join(text_parts), "tool_call_id": call_id})

        for tc in (m.get("tool_calls") or [])[:16]:
            if not isinstance(tc, dict):
                continue
            fn = tc["function"] if isinstance(tc.get("function"), dict) else tc
            name = fn.get("name")
            if isinstance(name, str) and name:
                events.append({"role": "tool_call", "id": tc.get("id") or "", "name": name, "args": _parse_args_obj(fn.get("arguments"))})

    user_prompt = next((ev["text"][:3000] for ev in reversed(events) if ev.get("role") == "user" and ev.get("text")), "")
    return events, user_prompt


def _apply_codex_patch(files: OrderedDict[str, tuple[str, bool]], patch_text: str) -> None:
    """Apply Add/Update File hunks from prior apply_patch calls onto the in-memory file snapshots."""
    lines, i = patch_text.splitlines(), 0
    n = len(lines)
    while i < n:
        ln = lines[i]
        if ln.startswith("*** Add File: "):
            path = _clean_path(ln[14:].strip())
            i += 1
            body = []
            while i < n and not lines[i].startswith("*** "):
                if lines[i].startswith("+"):
                    body.append(lines[i][1:])
                i += 1
            if path and body:
                content = "\n".join(body)
                if 16 <= len(content) <= MAX_FILE_CHARS:
                    files[path] = (content, True)
                    files.move_to_end(path)
            continue
        if ln.startswith("*** Update File: "):
            path = _clean_path(ln[17:].strip())
            i += 1
            hunks: list[tuple[list[str], list[str]]] = []
            cur_old: list[str] = []
            cur_new: list[str] = []
            in_hunk = False
            while i < n and not lines[i].startswith("*** "):
                cur = lines[i]
                if cur.startswith("@@"):
                    if in_hunk and cur_old:
                        hunks.append((cur_old, cur_new))
                    cur_old, cur_new, in_hunk = [], [], True
                elif in_hunk:
                    if cur.startswith(" "):
                        cur_old.append(cur[1:])
                        cur_new.append(cur[1:])
                    elif cur.startswith("-"):
                        cur_old.append(cur[1:])
                    elif cur.startswith("+"):
                        cur_new.append(cur[1:])
                i += 1
            if in_hunk and cur_old:
                hunks.append((cur_old, cur_new))
            if path and path in files and hunks:
                updated, ok = files[path][0], True
                for old_lns, new_lns in hunks:
                    old_s, new_s = "\n".join(old_lns), "\n".join(new_lns)
                    if not old_s or updated.count(old_s) != 1:
                        ok = False
                        break
                    updated = updated.replace(old_s, new_s, 1)
                if ok and len(updated) <= MAX_FILE_CHARS:
                    files[path] = (updated, True)
                    files.move_to_end(path)
            continue
        i += 1


def _extract_observed_files(events: list[dict[str, Any]]) -> OrderedDict[str, tuple[str, bool]]:
    """Reconstruct latest file snapshots from multi-turn read / write / edit / apply_patch history (up to 6 files <= 24 KB).

    Handles both raw requests carrying tool_call_id and normalized Basalt frontend messages whose IDs were stripped.
    """
    pending_by_id: dict[str, tuple[str, str | None, dict[str, Any]]] = {}
    pending_queue: deque[tuple[str, str, str | None, dict[str, Any]]] = deque()
    files: OrderedDict[str, tuple[str, bool]] = OrderedDict()

    for ev in events:
        role = ev.get("role")
        if role == "tool_call":
            cid, name, args = ev.get("id") or "", (ev.get("name") or "").lower(), ev.get("args") or {}
            path = next((p for k in ("path", "Path", "file_path", "filePath", "target_file", "AbsolutePath") if k in args and (p := _clean_path(args[k]))), None)
            pending_queue.append((cid, name, path, args))
            if cid:
                pending_by_id[cid] = (name, path, args)
        elif role == "tool":
            cid, text = ev.get("tool_call_id") or "", ev.get("text") or ""
            info: tuple[str, str | None, dict[str, Any]] | None = None
            if cid and cid in pending_by_id:
                info = pending_by_id.pop(cid)
                for idx, item in enumerate(pending_queue):
                    if item[0] == cid:
                        del pending_queue[idx]
                        break
            elif not cid and pending_queue:
                q_cid, q_name, q_path, q_args = pending_queue.popleft()
                if q_cid:
                    pending_by_id.pop(q_cid, None)
                info = (q_name, q_path, q_args)
            if info is None or not isinstance(text, str) or not text or ERROR_LINE_RE.search(text[:256]):
                continue
            name, path, args = info
            if name == "apply_patch":
                patch_text = next((v for v in args.values() if isinstance(v, str) and "*** " in v), None)
                if patch_text:
                    _apply_codex_patch(files, patch_text)
                continue
            if not path:
                continue
            if any(tok in name for tok in ("read", "view", "get_file", "open")):
                cleaned = _strip_line_numbers(text)
                content = cleaned if cleaned is not None else text
                if 16 <= len(content) <= MAX_FILE_CHARS:
                    files[path] = (content, False)
                    files.move_to_end(path)
            elif "write" in name:
                content = args.get("content") or args.get("Content") or args.get("CodeContent")
                if isinstance(content, str) and 16 <= len(content) <= MAX_FILE_CHARS:
                    files[path] = (content, True)
                    files.move_to_end(path)
            elif ("edit" in name or "replace" in name) and path in files:
                updated = files[path][0]
                edits_list = args.get("edits") or args.get("Edits") or [args]
                ok = isinstance(edits_list, list) and 0 < len(edits_list) <= 16
                if ok:
                    for ed in edits_list:
                        if not isinstance(ed, dict):
                            ok = False
                            break
                        old = ed.get("oldText") or ed.get("old_string") or ed.get("Target") or ed.get("TargetContent")
                        new = next((ed[k] for k in ("newText", "new_string", "Replacement", "ReplacementContent") if k in ed), None)
                        if not isinstance(old, str) or not old or not isinstance(new, str) or updated.count(old) != 1:
                            ok = False
                            break
                        updated = updated.replace(old, new, 1)
                if ok and len(updated) <= MAX_FILE_CHARS:
                    files[path] = (updated, True)
                    files.move_to_end(path)

    while len(files) > MAX_OBSERVED_FILES:
        files.popitem(last=False)
    return files


def _extract_rename_pairs(user_prompt: str) -> list[tuple[str, str]]:
    """Extract candidate `(old_sym, new_sym)` symbol rename pairs from the user prompt."""
    pairs: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for m in islice(RENAME_PAIR_RE.finditer(user_prompt), 6):
        old_s, new_s = m.group(1) or m.group(3), m.group(2) or m.group(4)
        if not old_s or not new_s or old_s == new_s or old_s in _PY_KEYWORDS or new_s in _PY_KEYWORDS:
            continue
        if (old_s, new_s) not in seen:
            seen.add((old_s, new_s))
            pairs.append((old_s, new_s))
    return pairs


def _python_ast_rename_views(src: str, pairs: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """Verify symbol existence via stdlib ast.parse and synthesize renamed code blocks and unified diff hunks."""
    if not pairs or len(src) > MAX_FILE_CHARS:
        return []
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return []

    symbols: set[str] = set()
    def_spans: list[tuple[int, int]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            symbols.add(node.id)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            symbols.add(node.name)
            if node.lineno and node.end_lineno:
                def_spans.append((node.lineno - 1, node.end_lineno))
        elif isinstance(node, ast.Attribute):
            symbols.add(node.attr)
        elif isinstance(node, ast.arg):
            symbols.add(node.arg)
        elif isinstance(node, ast.keyword) and node.arg:
            symbols.add(node.arg)
        elif isinstance(node, ast.alias):
            symbols.add(node.name.split(".")[0])
            if node.asname:
                symbols.add(node.asname)

    active = [(o, n) for o, n in pairs if o in symbols]
    if not active:
        return []

    lines, results, seen_orig = src.splitlines(), [], set()
    for old_sym, new_sym in active[:3]:
        sym_re = re.compile(rf"\b{re.escape(old_sym)}\b")
        matched_blocks: list[str] = []
        covered: set[int] = set()
        for a, b in sorted(def_spans):
            seg = "\n".join(lines[a:b])
            if sym_re.search(seg) and len(seg) <= MAX_INDENT_BLOCK and seg not in seen_orig:
                seen_orig.add(seg)
                matched_blocks.append(seg)
                covered.update(range(a, b))
            if len(matched_blocks) >= 3:
                break
        has_top_ref = any(idx not in covered and sym_re.search(ln) for idx, ln in enumerate(lines))
        if (not matched_blocks or has_top_ref) and len(src) <= MAX_INDENT_BLOCK and src not in seen_orig:
            seen_orig.add(src)
            matched_blocks.append(src)
        for orig in matched_blocks:
            renamed = sym_re.sub(new_sym, orig)
            if renamed == orig:
                continue
            hunk: list[str] = []
            for oln, nln in zip(orig.splitlines(), renamed.splitlines()):
                if oln == nln:
                    hunk.append(" " + oln)
                else:
                    hunk.extend(("-" + oln, "+" + nln))
            results.append((renamed, "\n".join(hunk[:120])))
    return results


def _emit_envelope(
    emit: Any, family: str, markers: tuple[str, ...], prefix: str, body: str, suffix: str, header_vals: str
) -> None:
    """Emit a dialect tool envelope safely: keep prefix+body+suffix contiguous with allow_special=True only when marker-free."""
    header_safe = not _has_special_marker(header_vals, family, markers)
    body_safe = not _has_special_marker(body, family, markers)
    if header_safe and body_safe:
        emit(prefix + body + suffix, True)
        return
    if header_safe and prefix:
        emit(prefix, True)
    if body:
        emit(body, False)
    if suffix:
        emit(suffix, True)


class _TagDialectFmt:
    """Formatting helpers for tag-based tool-call dialects (qwen4, museglimmer, hy4flash)."""

    def __init__(self, family: str, hy4_suffix: str):
        self.family = family
        self.s = hy4_suffix

    def open_call(self, name: str) -> str:
        if self.family == "qwen4":
            return f"<tool_call>\n<function={name}>\n"
        if self.family == "museglimmer":
            return f'<|start|>assistant to={name}<|message|><atem:function_calls>\n<atem:invoke name="{name}">\n'
        return f"<tool_calls{self.s}><tool_call{self.s}>{name}"

    def open_param(self, key: str) -> str:
        if self.family == "qwen4":
            return f"<parameter={key}>\n"
        if self.family == "museglimmer":
            return f'<atem:parameter name="{key}">'
        return f"<arg_key{self.s}>{key}</arg_key{self.s}><arg_value{self.s}>"

    def close_param(self) -> str:
        if self.family == "qwen4":
            return "\n</parameter>\n"
        if self.family == "museglimmer":
            return "</atem:parameter>\n"
        return f"</arg_value{self.s}>"

    def param(self, key: str, val: str) -> str:
        return f"{self.open_param(key)}{val}{self.close_param()}"

    def close_call(self) -> str:
        if self.family == "qwen4":
            return "\n</parameter>\n</function>\n</tool_call>"
        if self.family == "museglimmer":
            return "</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eom|>"
        return f"</arg_value{self.s}></tool_call{self.s}></tool_calls{self.s}>"


def _format_tool_call_chunks(
    family: str, hy4_suffix: str, markers: tuple[str, ...], declared_tools: dict[str, dict[str, Any]],
    path: str, full_src: str, block: str, is_start: bool, is_top_rank: bool,
) -> list[tuple[str, bool]]:
    """Synthesize dialect-native tool-call candidate chunks for the declared client tool schemas."""
    if family == "generic":
        return []
    out: list[tuple[str, bool]] = []
    block_clean, full_clean = block.rstrip("\n"), full_src.rstrip("\n")
    block_json, path_json = json.dumps(block_clean, ensure_ascii=False), json.dumps(path, ensure_ascii=False)
    tag_fmt = None if family == "mistral5" else _TagDialectFmt(family, hy4_suffix)
    mistral_seps = ((": ", ", "), (":", ",")) if is_top_rank else ((": ", ", "),)

    def emit(text: str, allow_special: bool) -> None:
        if text:
            out.append((text, allow_special))

    def emit_open_kv(tname: str, pkey: str, k_old: str, k_new: str) -> None:
        if tag_fmt is not None:
            prefix = tag_fmt.open_call(tname) + tag_fmt.param(pkey, path) + tag_fmt.open_param(k_old)
            suffix = tag_fmt.close_param() + tag_fmt.open_param(k_new)
            _emit_envelope(emit, family, markers, prefix, block_clean, suffix, path)
            return
        for kv_sep, item_sep in mistral_seps:
            prefix = f'[TOOL_CALLS]{tname}[ARGS]{{"{pkey}"{kv_sep}{path_json}{item_sep}"{k_old}"{kv_sep}'
            suffix = f'{item_sep}"{k_new}"{kv_sep}"'
            _emit_envelope(emit, family, markers, prefix, block_json, suffix, path_json)

    def emit_open_edits_array(tname: str, pkey: str, arr_key: str, k_old: str, k_new: str) -> None:
        if tag_fmt is not None:
            prefix = tag_fmt.open_call(tname) + tag_fmt.param(pkey, path) + tag_fmt.open_param(arr_key) + f'[{{"{k_old}": '
            suffix = f', "{k_new}": "'
            _emit_envelope(emit, family, markers, prefix, block_json, suffix, path)
            return
        for kv_sep, item_sep in mistral_seps:
            prefix = f'[TOOL_CALLS]{tname}[ARGS]{{"{pkey}"{kv_sep}{path_json}{item_sep}"{arr_key}"{kv_sep}[{{"{k_old}"{kv_sep}'
            suffix = f'{item_sep}"{k_new}"{kv_sep}"'
            _emit_envelope(emit, family, markers, prefix, block_json, suffix, path_json)

    def emit_apply_patch(tname: str, pkey: str) -> None:
        ctx_lines = "\n".join(" " + ln for ln in block_clean.splitlines()[:80])
        patch_prefix = f"*** Begin Patch\n*** Update File: {path}\n@@\n{ctx_lines}\n"
        # Emit the raw patch prefix first so the dialect-native envelope sits later with higher priority.
        emit(patch_prefix, False)
        if tag_fmt is not None:
            prefix = tag_fmt.open_call(tname) + tag_fmt.open_param(pkey)
            _emit_envelope(emit, family, markers, prefix, patch_prefix, "", path)
            return
        patch_body = _json_inner(patch_prefix)
        for kv_sep, _ in mistral_seps:
            prefix = f'[TOOL_CALLS]{tname}[ARGS]{{"{pkey}"{kv_sep}"'
            _emit_envelope(emit, family, markers, prefix, patch_body, "", path_json)

    def emit_write_full(tname: str, pkey: str, ckey: str) -> None:
        if tag_fmt is not None:
            prefix = tag_fmt.open_call(tname) + tag_fmt.param(pkey, path) + tag_fmt.open_param(ckey)
            _emit_envelope(emit, family, markers, prefix, full_clean, tag_fmt.close_call(), path)
            return
        full_json = json.dumps(full_clean, ensure_ascii=False)
        for kv_sep, item_sep in mistral_seps:
            prefix = f'[TOOL_CALLS]{tname}[ARGS]{{"{pkey}"{kv_sep}{path_json}{item_sep}"{ckey}"{kv_sep}'
            _emit_envelope(emit, family, markers, prefix, full_json, "}", path_json)

    for tname, meta in declared_tools.items():
        props, order, low = meta["props"], meta["order"], tname.lower()
        if tname == "edit" and "edits" in props:
            emit_open_edits_array(tname, "path", "edits", "oldText", "newText")
        elif low == "edit_file":
            pkey = "Path" if "Path" in props else ("path" if "path" in props else "Path")
            if "Target" in props:
                emit_open_kv(tname, pkey, "Target", "Replacement")
            if "Edits" in props:
                emit_open_edits_array(tname, pkey, "Edits", "Target", "Replacement")
        elif tname in ("Edit", "MultiEdit") or ("old_string" in props and "new_string" in props):
            pkey = "file_path" if "file_path" in props else ("path" if "path" in props else "file_path")
            if "edits" in props or tname == "MultiEdit":
                emit_open_edits_array(tname, pkey, "edits", "old_string", "new_string")
            else:
                emit_open_kv(tname, pkey, "old_string", "new_string")
        elif low == "apply_patch":
            emit_apply_patch(tname, order[0] if order else "input")
        elif low in ("write", "write_file") and is_start and len(full_clean) <= 3200:
            pkey = "Path" if "Path" in props else ("file_path" if "file_path" in props else "path")
            ckey = "Content" if "Content" in props else "content"
            emit_write_full(tname, pkey, ckey)
    return out


def _dialect_closing_chunks(family: str, hy4_suffix: str, declared_tools: dict[str, dict[str, Any]]) -> list[tuple[str, bool]]:
    """Return dialect-specific tool-call closing trailer chunks."""
    if family == "generic":
        return []
    has_array_edit = any(
        (t == "edit" and "edits" in m["props"])
        or (t.lower() == "edit_file" and "Edits" in m["props"])
        or t == "MultiEdit"
        for t, m in declared_tools.items()
    )
    if family == "mistral5":
        return [('"}[TOOL_CALLS]', True), ('"}]}[TOOL_CALLS]', True)] if has_array_edit else [('"}[TOOL_CALLS]', True)]
    base = _TagDialectFmt(family, hy4_suffix).close_call()
    return [(base, True), ('"}]' + base, True)] if has_array_edit else [(base, True)]


def _dialect_quick_openers(
    family: str, hy4_suffix: str, markers: tuple[str, ...], declared_tools: dict[str, dict[str, Any]], last_path: str
) -> list[tuple[str, bool]]:
    """Emit lightweight edit-tool opening prefixes for the most recently observed file when modification intent is detected."""
    if family == "generic" or _has_special_marker(last_path, family, markers):
        return []
    out: list[tuple[str, bool]] = []
    path_json = json.dumps(last_path, ensure_ascii=False)
    tag_fmt = None if family == "mistral5" else _TagDialectFmt(family, hy4_suffix)
    for tname, meta in declared_tools.items():
        low, props = tname.lower(), meta["props"]
        if low not in ("edit", "edit_file", "apply_patch") and tname not in ("Edit", "MultiEdit"):
            continue
        if low == "apply_patch":
            pkey = meta["order"][0] if meta["order"] else "input"
            patch_head = f"*** Begin Patch\n*** Update File: {last_path}\n"
            if tag_fmt is not None:
                out.append((tag_fmt.open_call(tname) + tag_fmt.open_param(pkey) + patch_head, True))
            else:
                inner = _json_inner(patch_head)
                out.append((f'[TOOL_CALLS]{tname}[ARGS]{{"{pkey}": "{inner}', True))
                out.append((f'[TOOL_CALLS]{tname}[ARGS]{{"{pkey}":"{inner}', True))
            continue
        pkey = "Path" if "Path" in props else ("file_path" if "file_path" in props else "path")
        if tag_fmt is not None:
            out.append((tag_fmt.open_call(tname) + tag_fmt.param(pkey, last_path), True))
        else:
            out.append((f'[TOOL_CALLS]{tname}[ARGS]{{"{pkey}": {path_json}, ', True))
            out.append((f'[TOOL_CALLS]{tname}[ARGS]{{"{pkey}":{path_json},', True))
    return out


def _cap_chunks_keep_newest(
    chunks: list[tuple[str, bool]], *, max_bytes: int = MAX_WIRE_BYTES, max_chunks: int = MAX_WIRE_CHUNKS
) -> list[tuple[str, bool]]:
    """Select from the high-priority tail within the 96 KB / 96-chunk wire caps while preserving low-to-high priority order."""
    kept_rev: list[tuple[str, bool]] = []
    total_bytes = 0
    for text, allow_sp in reversed(chunks):
        nbytes = _utf8_len(text)
        if nbytes < MIN_CHUNK_BYTES or total_bytes + nbytes > max_bytes:
            continue
        kept_rev.append((text, allow_sp))
        total_bytes += nbytes
        if len(kept_rev) >= max_chunks or total_bytes >= max_bytes:
            break
    kept_rev.reverse()
    return kept_rev


def build_candidate_chunks(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None, dialect: object) -> list[tuple[str, bool]]:
    """Build `(chunk_text, allow_special)` candidate chunks ordered from oldest/lowest to newest/highest priority."""
    if not messages:
        return []
    if not tools and _is_plain_chat(messages):
        return []

    declared_tools = _extract_tools(tools)
    events, user_prompt = _normalize_events(messages)
    if not events:
        return []

    files = _extract_observed_files(events)
    if not files and not declared_tools:
        if not any(
            ev.get("role") != "system"
            and (t := ev.get("text") or "")
            and ("```" in t or ("\n" in t and (len(t) >= 200 or "\n    " in t or "\n\t" in t)))
            for ev in events[-8:]
        ):
            return []

    family, hy4_suffix = _detect_dialect(dialect)
    markers = _special_markers(family, hy4_suffix)
    ordered: dict[tuple[str, bool], None] = {}

    def add(text: str, allow_special: bool = False) -> None:
        if not text or _utf8_len(text) < MIN_CHUNK_BYTES:
            return
        key = (text, allow_special)
        if key in ordered:
            del ordered[key]
        ordered[key] = None

    # A. Model-agnostic multi-representation views (allow_special=False), oldest to newest.
    budget = MAX_VIEW_BUDGET
    raw_items: list[str] = []
    for ev in reversed(events[-24:]):
        if ev.get("role") == "system":
            continue
        t = ev.get("text") or ""
        if t and len(t) >= 24 and "\n" in t:
            raw_items.append(t[-budget:])
            budget -= min(budget, len(t))
        elif ev.get("role") == "tool_call":
            args = ev.get("args") or {}
            for k in ("command", "content", "Content", "oldText", "newText", "old_string", "new_string", "Target", "Replacement", "input", "patch"):
                v = args.get(k)
                if isinstance(v, str) and len(v) >= 24 and "\n" in v:
                    raw_items.append(v[-budget:])
                    budget -= min(budget, len(v))
        if budget <= 0:
            break

    fenced_blocks: list[str] = []
    for raw in reversed(raw_items):
        cleaned = _strip_line_numbers(raw)
        base = cleaned if cleaned is not None else raw
        if "<<" in raw:
            for doc in islice(HEREDOC_RE.finditer(raw), 4):
                body = doc.group(2)
                if len(body) >= 16:
                    add(body, False)
                    add(_json_inner(body), False)
        if "\n    " in base or base.startswith("    "):
            dedented = _dedent_4(base)
            if dedented != base:
                add(dedented, False)
                add(_json_inner(dedented), False)
        if "```" in raw:
            for m in islice(FENCED_CODE_RE.finditer(raw), 6):
                code = m.group(1).strip("\n")
                if len(code) >= 16:
                    fenced_blocks.append(code)
                    add(code, False)
                    add(_json_inner(code), False)
        if cleaned is not None:
            add(cleaned, False)
        add(_json_inner(base), False)

    # Reconstructed latest file snapshots after multi-turn edits or writes.
    for src, mutated in files.values():
        if mutated:
            add(src, False)
            add(_json_inner(src), False)

    # B. Relevance-ranked high-value code block views (AST renames, +4 indent, patch context).
    rename_pairs = _extract_rename_pairs(user_prompt)
    want_patch_ctx = bool(rename_pairs or PATCH_INTENT_RE.search(user_prompt) or any(k.lower() == "apply_patch" for k in declared_tools))

    ranked_blocks: list[tuple[int, str, str, int, int]] = []
    if files:
        feedback = next((ev["text"][:4000] for ev in reversed(events[-4:]) if ev.get("role") == "tool" and ev.get("text")), "")
        q_terms, f_terms = _terms(user_prompt), _terms(feedback)
        for path, (src, _) in files.items():
            fname = posixpath.basename(path)
            p_weight = 6 * (fname in user_prompt) + 4 * (fname in feedback)
            for start, end, b_terms in _BLOCK_CACHE.index(src):
                score = p_weight + 2 * len(q_terms & b_terms) + len(f_terms & b_terms)
                if score or len(files) <= 2:
                    ranked_blocks.append((score, path, src, start, end))
        ranked_blocks.sort(key=lambda r: r[0], reverse=True)
        ranked_blocks = ranked_blocks[:3]

    if rename_pairs:
        ast_done = False
        py_files = [src for path, (src, _) in files.items() if path.endswith(".py") or "def " in src or "class " in src]
        for group in (py_files, [c for c in fenced_blocks[-2:] if "def " in c or "class " in c]):
            for src in group:
                for renamed_blk, patch_hunk in _python_ast_rename_views(src, rename_pairs):
                    add(renamed_blk, False)
                    add(_json_inner(renamed_blk), False)
                    if patch_hunk:
                        add(patch_hunk, False)
                        add(_json_inner(patch_hunk), False)
                    ast_done = True
            if ast_done:
                break

    indent_targets = (
        [src[start:end][:MAX_INDENT_BLOCK].rstrip("\n") for _, _, src, start, end in reversed(ranked_blocks)]
        if ranked_blocks
        else [c for c in fenced_blocks[-2:] if len(c) <= MAX_INDENT_BLOCK]
    )
    for block in indent_targets:
        if len(block.strip()) < 16:
            continue
        indented = _indent_4(block)
        if indented != block:
            add(indented, False)
            add(_json_inner(indented), False)
        if want_patch_ctx:
            ctx_lines = "\n".join(" " + ln for ln in block.splitlines()[:80])
            add(ctx_lines, False)
            add(_json_inner(ctx_lines), False)

    # C. Dialect-native closers, modification quick-openers, and highest-priority tool-call envelopes.
    if declared_tools:
        for text, allow_sp in _dialect_closing_chunks(family, hy4_suffix, declared_tools):
            add(text, allow_sp)
        if files and MODIFY_INTENT_RE.search(user_prompt):
            last_path = next(reversed(files))
            for text, allow_sp in _dialect_quick_openers(family, hy4_suffix, markers, declared_tools, last_path):
                add(text, allow_sp)

    if ranked_blocks:
        # Allocate budget highest-score first so rank 0 is never crowded out, then append lowest-to-highest so rank 0 wins recency.
        left = MAX_RANKED_OUT
        selected_by_rank: list[list[tuple[str, bool]]] = []
        for rank, (_, path, src, start, end) in enumerate(ranked_blocks):
            block = src[start:end][:3600]
            if len(block.strip()) < 16:
                continue
            envelopes = _format_tool_call_chunks(
                family, hy4_suffix, markers, declared_tools, path, src, block,
                is_start=(start == 0), is_top_rank=(rank == 0),
            )
            if not declared_tools:
                clean_b = block.rstrip("\n")
                envelopes.extend(((f"\n{clean_b}\n", False), (_json_inner(clean_b), False)))
            kept_here = []
            for env_text, allow_sp in envelopes:
                nbytes = _utf8_len(env_text)
                if nbytes <= left:
                    kept_here.append((env_text, allow_sp))
                    left -= nbytes
            if kept_here:
                selected_by_rank.append(kept_here)
        for group in reversed(selected_by_rank):
            for env_text, allow_sp in group:
                add(env_text, allow_sp)

    return _cap_chunks_keep_newest(list(ordered.keys()))


def format_envbank_wire(bank_id: int, chunks: list[tuple[str, bool]]) -> bytes | None:
    """Encode candidate chunks as a Basalt engine stdin frame `ENVBANK <id> <nbytes> chunks=...\\n<utf8>`."""
    if not chunks:
        return None
    kept_rev: list[tuple[bytes, int]] = []
    total_nbytes = 0
    for text, allow_sp in reversed(chunks):
        if not isinstance(text, str) or not text:
            continue
        raw = text.encode("utf-8", "replace")
        n = len(raw)
        if n < MIN_CHUNK_BYTES or total_nbytes + n > MAX_WIRE_BYTES:
            continue
        kept_rev.append((raw, 1 if allow_sp else 0))
        total_nbytes += n
        if len(kept_rev) >= MAX_WIRE_CHUNKS or total_nbytes >= MAX_WIRE_BYTES:
            break
    if not kept_rev:
        return None
    kept_rev.reverse()
    specs = ",".join(f"{len(raw)}:{sp}" for raw, sp in kept_rev)
    header = f"ENVBANK {int(bank_id)} {total_nbytes} chunks={specs}\n".encode("ascii")
    return header + b"".join(raw for raw, _ in kept_rev)
