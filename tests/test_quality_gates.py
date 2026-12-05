"""Automated codebase quality gates enforced in CI."""

from __future__ import annotations

import ast
import re
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
MAX_MODULE_LINES = 300
MAX_FUNCTION_ARGS = 5
ALLOWED_ANY_FILES = frozenset({"env.py"})
ALLOWED_NOQA_FILES = frozenset({"safe_proc.py"})


def _iter_src_py() -> list[Path]:
    return sorted(SRC_DIR.rglob("*.py"))


def test_modules_under_max_lines() -> None:
    """Every Python module in src/ must stay within 300 lines."""
    too_long = [
        f"{p.relative_to(SRC_DIR)} ({len(p.read_text(encoding='utf-8').splitlines())} lines)"
        for p in _iter_src_py()
        if len(p.read_text(encoding="utf-8").splitlines()) > MAX_MODULE_LINES
    ]
    assert not too_long, f"Modules exceeding {MAX_MODULE_LINES} lines: {too_long}"


def test_zero_global_type_ignore_print_or_assert_in_src() -> None:
    """Enforce CONTRIBUTING.md: zero global, # type: ignore, print(), or assert in src/."""
    violations: list[str] = []
    for path in _iter_src_py():
        text = path.read_text(encoding="utf-8")
        rel = path.relative_to(SRC_DIR)
        if "# type: ignore" in text:
            violations.append(f"{rel}: # type: ignore")
        tree = ast.parse(text)
        for node in ast.walk(tree):
            if isinstance(node, ast.Global):
                violations.append(f"{rel}:{node.lineno}: global")
            elif isinstance(node, ast.Assert):
                violations.append(f"{rel}:{node.lineno}: assert")
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "print":
                violations.append(f"{rel}:{node.lineno}: print()")
    assert not violations, f"CONTRIBUTING.md violations in src/: {violations}"


def test_function_parameter_limit() -> None:
    """All functions/methods in src/ must accept at most 5 parameters (excluding self/cls)."""
    too_many: list[str] = []
    for path in _iter_src_py():
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                argc = len(node.args.posonlyargs) + len(node.args.args) + len(node.args.kwonlyargs)
                if node.args.args and node.args.args[0].arg in ("self", "cls"):
                    argc -= 1
                if argc > MAX_FUNCTION_ARGS:
                    too_many.append(f"{path.relative_to(SRC_DIR)}:{node.name} ({argc} args)")
    assert not too_many, f"Functions exceeding {MAX_FUNCTION_ARGS} args: {too_many}"


def test_any_and_noqa_allowlist() -> None:
    """Restrict `Any` (<= 3 in Gymnasium env.py) and `noqa` (<= 2 in safe_proc.py)."""
    any_re = re.compile(r"\bAny\b")
    noqa_re = re.compile(r"\bnoqa\b")
    any_hits: list[str] = []
    noqa_hits: list[str] = []
    for path in _iter_src_py():
        text = path.read_text(encoding="utf-8")
        if path.name not in ALLOWED_ANY_FILES and any_re.search(text):
            any_hits.append(str(path.relative_to(SRC_DIR)))
        if path.name not in ALLOWED_NOQA_FILES and noqa_re.search(text):
            noqa_hits.append(str(path.relative_to(SRC_DIR)))
    assert not any_hits, f"Disallowed `Any` in: {any_hits}"
    assert not noqa_hits, f"Disallowed `noqa` in: {noqa_hits}"
