"""Per-request Beryl / BGA runtime ablation gate.

In per-request mode (BERYL_PER_REQUEST=1, BERYL_MODE=per_request, or BASALT_ABLATION_MODE=per_request),
a request controls the runtime gate via HTTP header X-Beryl-Gate ("0"|"1") and/or top-level JSON integer
beryl_gate (0|1). Any conflicting, malformed, duplicated, or mixed-protocol input fails closed to gate=0.
All control fields are stripped from the JSON dict so sampling / request validation is unaffected.

In global mode (per-request env unset), control fields are still stripped, and no bga2= key is emitted
so the engine preserves its default-on local behavior.
"""
from __future__ import annotations

import os
from pathlib import Path

REQUEST_KEY = "_beryl_gate"
HEADER_NAME = "X-Beryl-Gate"
BODY_FIELD = "beryl_gate"

_MIXED_FIELDS_LOWER = frozenset({
    "vllm_xargs",
    "cache_salt",
    "bga2",
    "x-beryl-gate",
})
_TRUE_STRS = frozenset({"1", "true", "yes", "on"})
_PER_REQ_MODES = frozenset({"per_request", "per-request", "request"})
_BGA_MAGICS = (b"BGX3", b"BGA3", b"BGA2", b"BGA1")
_MISSING = object()


def _env_lower(name: str) -> str:
    return os.environ.get(name, "").strip().lower()


def env_per_request() -> bool:
    if _env_lower("BERYL_PER_REQUEST") in _TRUE_STRS:
        return True
    if _env_lower("BERYL_MODE") in _PER_REQ_MODES:
        return True
    if _env_lower("BASALT_ABLATION_MODE") in _PER_REQ_MODES:
        return True
    return False


def env_default_gate() -> int:
    raw = _env_lower("BERYL_DEFAULT_GATE") or _env_lower("BASALT_ABLATION_DEFAULT_GATE")
    if raw in ("0", "false", "off", "no", "stock"):
        return 0
    if raw in ("1", "true", "on", "yes", "bga2", "beryl"):
        return 1
    return 0 if env_per_request() else 1


def env_path() -> str:
    return os.environ.get("BERYL_BGA_PATH", "").strip() or os.environ.get("BASALT_ABLATION", "").strip()


def validate_startup_env() -> None:
    """Fail closed at server startup if per-request mode is enabled without a valid BGA table."""
    if not env_per_request():
        return
    path_str = env_path()
    if not path_str:
        raise ValueError("Beryl per-request mode enabled but BERYL_BGA_PATH / BASALT_ABLATION is unset")
    p = Path(path_str)
    if not p.is_file():
        raise ValueError(f"BGA table file not found: {path_str}")
    try:
        with p.open("rb") as f:
            magic = f.read(4)
    except OSError as e:
        raise ValueError(f"BGA table unreadable ({path_str}): {e}") from e
    if magic not in _BGA_MAGICS:
        raise ValueError(f"BGA table invalid magic in {path_str}: {magic!r}")


def _extract_header_values(headers) -> list[str]:
    if headers is None:
        return []
    get_all = getattr(headers, "get_all", None)
    if callable(get_all):
        vals = get_all(HEADER_NAME)
        return list(vals) if vals else []
    target = HEADER_NAME.lower()
    if isinstance(headers, dict):
        return [str(v) for k, v in headers.items() if str(k).lower() == target]
    if isinstance(headers, (list, tuple)):
        out = []
        for item in headers:
            if isinstance(item, (list, tuple)) and len(item) == 2:
                k, v = item
                ks = k.decode("latin1") if isinstance(k, (bytes, bytearray)) else str(k)
                vs = v.decode("latin1") if isinstance(v, (bytes, bytearray)) else str(v)
                if ks.lower() == target:
                    out.append(vs)
        return out
    val = getattr(headers, "get", lambda *_: None)(HEADER_NAME)
    return [] if val is None else [str(val)]


def _parse_single_header(headers) -> tuple[bool, bool, int]:
    """Return (present, valid, gate) for X-Beryl-Gate. Duplicate headers or comma lists are invalid."""
    vals = _extract_header_values(headers)
    if not vals:
        return False, False, 0
    if len(vals) != 1:
        return True, False, 0
    raw = vals[0]
    if "," in raw:
        return True, False, 0
    s = raw.strip()
    if s == "1":
        return True, True, 1
    if s == "0":
        return True, True, 0
    return True, False, 0


def _strip_mixed_and_extract_body(req: dict) -> tuple[object, bool]:
    """Pop beryl_gate and strip any mixed-protocol fields at top level and inside extra_body."""
    mixed = False
    body_val = _MISSING
    for k in list(req.keys()):
        kl = k.lower()
        if k == BODY_FIELD:
            body_val = req.pop(k)
        elif kl == BODY_FIELD or kl in _MIXED_FIELDS_LOWER:
            req.pop(k)
            mixed = True
    eb = req.get("extra_body")
    if isinstance(eb, dict):
        for k in list(eb.keys()):
            kl = k.lower()
            if kl == BODY_FIELD or kl in _MIXED_FIELDS_LOWER:
                eb.pop(k)
                mixed = True
    return body_val, mixed


def apply_request_bga2(req: dict, headers) -> int | None:
    """Parse and strip Beryl gate fields, returning 0|1 in per-request mode or None in global mode."""
    if not isinstance(req, dict):
        return None
    req.pop(REQUEST_KEY, None)
    body_val, mixed = _strip_mixed_and_extract_body(req)
    if not env_per_request():
        return None

    hdr_present, hdr_ok, hdr_gate = _parse_single_header(headers)
    body_present = body_val is not _MISSING
    body_ok = (type(body_val) is int) and (body_val in (0, 1))

    if mixed or (hdr_present and not hdr_ok) or (body_present and not body_ok):
        gate = 0
    elif hdr_present and body_present:
        gate = 1 if (hdr_gate == 1 and body_val == 1) else 0
    elif hdr_present:
        gate = hdr_gate
    elif body_present:
        gate = int(body_val)
    else:
        gate = env_default_gate()

    req[REQUEST_KEY] = gate
    return gate
