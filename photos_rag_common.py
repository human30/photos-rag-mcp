"""Dependency-free helpers shared by the server and the bundle loader."""
from __future__ import annotations

import re
from typing import Any

# Keep in sync with [project].version in pyproject.toml (enforced by unit test).
__version__ = "1.1.0"

UUID_RE = re.compile(r"[0-9A-Fa-f]{8}(?:-[0-9A-Fa-f]{4}){3}-[0-9A-Fa-f]{12}")

_TRUE_STRINGS = frozenset({"1", "true", "t", "yes", "y", "on"})
_FALSE_STRINGS = frozenset({"0", "false", "f", "no", "n", "off"})


def normalize_uuid(raw: Any) -> str | None:
    """Return the canonical uppercase 8-4-4-4-12 UUID, or None if malformed."""
    if not isinstance(raw, str):
        return None
    s = raw.strip()
    return s.upper() if UUID_RE.fullmatch(s) else None


def parse_bool(raw: Any) -> bool | None:
    """Parse an explicit boolean; None/blank means absent, anything ambiguous raises ValueError."""
    if raw is None or isinstance(raw, bool):
        return raw
    if isinstance(raw, (int, float)) and raw in (0, 1):
        return bool(raw)
    if isinstance(raw, str):
        s = raw.strip().lower()
        if not s:
            return None
        if s in _TRUE_STRINGS:
            return True
        if s in _FALSE_STRINGS:
            return False
    raise ValueError(f"Ambiguous boolean value: {raw!r}")
