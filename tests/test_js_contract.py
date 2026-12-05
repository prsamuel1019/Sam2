"""Verify frontend JS modules only read fields defined in ArenaFrame."""

from __future__ import annotations

import re
from pathlib import Path

from src.dashboard.schemas import ArenaFrame

STATIC_DIR = Path(__file__).resolve().parent.parent / "src" / "dashboard" / "static"
FRAME_FIELD_RE = re.compile(r"\bframe\.([a-zA-Z_][a-zA-Z0-9_]*)\b")
WS_ENVELOPE_FIELDS = frozenset({"error"})


def test_js_frame_fields_match_arena_frame_schema() -> None:
    """Every frame.<field> accessed in static JS must be declared on ArenaFrame."""
    allowed_fields = set(ArenaFrame.__annotations__.keys()) | WS_ENVELOPE_FIELDS
    unknown: list[str] = []
    for js_file in sorted(STATIC_DIR.glob("*.js")):
        text = js_file.read_text(encoding="utf-8")
        for match in FRAME_FIELD_RE.finditer(text):
            field = match.group(1)
            if field not in allowed_fields:
                unknown.append(f"{js_file.name}: frame.{field}")
    assert not unknown, f"Unknown ArenaFrame fields referenced in JS: {unknown}"


def test_js_has_no_any_annotations() -> None:
    """Frontend JSDoc must not use `any` escape hatches."""
    bad: list[str] = []
    any_re = re.compile(r"\{[^}]*\bany\b[^}]*\}")
    for js_file in sorted(STATIC_DIR.glob("*.js")):
        text = js_file.read_text(encoding="utf-8")
        if any_re.search(text):
            bad.append(js_file.name)
    assert not bad, f"JSDoc `any` found in: {bad}"
