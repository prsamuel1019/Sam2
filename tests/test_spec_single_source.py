"""Guardrail test ensuring domain dimension constants are defined only in src/spec.py."""

from __future__ import annotations

import ast
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
SPEC_FILE = (SRC_DIR / "spec.py").resolve()
SINGLE_SOURCE_NAMES = frozenset(
    {
        "ARENA_W",
        "ARENA_H",
        "NUM_TILES",
        "HAND_SIZE",
        "WAIT_ACTION",
        "WAIT_ACTION_IDX",
        "WAIT_SLOT",
        "WAIT_CARD_ACTION",
        "NUM_CARD_ACTIONS",
        "DECK_SIZE",
        "MAX_ELIXIR",
        "GRID_CHANNELS",
        "SCALAR_DIM",
    }
)


def _assigned_top_level_names(py_file: Path) -> set[str]:
    """Return top-level module constant names assigned in py_file."""
    tree = ast.parse(py_file.read_text(encoding="utf-8"))
    found: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id in SINGLE_SOURCE_NAMES:
                    found.add(tgt.id)
        elif (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id in SINGLE_SOURCE_NAMES
        ):
            found.add(node.target.id)
    return found


def test_domain_constants_single_source_in_spec() -> None:
    """Fail if any canonical dimension/action constant is defined outside src/spec.py."""
    assert SPEC_FILE.exists()
    violations: list[str] = []
    for py_file in sorted(SRC_DIR.rglob("*.py")):
        if py_file.resolve() == SPEC_FILE:
            continue
        dups = _assigned_top_level_names(py_file)
        if dups:
            violations.append(f"{py_file.relative_to(SRC_DIR.parent)}: {sorted(dups)}")
    assert violations == [], f"Duplicate domain constant definitions found: {violations}"
