"""Unit tests for the enriched card database builder and level-scaling helpers."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from src.config import RAW_CARDS_CSV_PATH
from src.env.build_cards_db import (
    _fallback_mechanics,
    _resolve_level_stats,
    _safe_float,
    build_enriched_database,
)

if TYPE_CHECKING:
    from pathlib import Path

    import pytest


def test_safe_float_and_level_fallback() -> None:
    """Verify CSV numeric parsing and level-11 scaling from fallback levels."""
    assert _safe_float(None) == 0.0
    assert _safe_float("  ") == 0.0
    assert _safe_float("bad") == 0.0
    assert _safe_float("123.5") == 123.5

    assert _resolve_level_stats({"hitpoints11": "500", "damage11": "100"}) == (500.0, 100.0)
    hp, dmg = _resolve_level_stats({"hitpoints9": "100", "damage9": "50"})
    assert hp == round(100 * (1.1**2), 1)
    assert dmg == round(50 * (1.1**2), 1)
    assert _resolve_level_stats({}) == (0.0, 0.0)

    assert _fallback_mechanics(500.0)["card_type"] == "troop"
    assert _fallback_mechanics(0.0)["card_type"] == "spell"


def test_build_enriched_database_roundtrip(tmp_path: Path) -> None:
    """Build enriched JSON from the raw Clash Royale CSV and verify supplemental cards."""
    out_path = tmp_path / "cards_enriched.json"
    cards = build_enriched_database(RAW_CARDS_CSV_PATH, out_path)
    assert out_path.exists()
    parsed = json.loads(out_path.read_text(encoding="utf-8"))
    assert len(cards) == len(parsed) >= 100
    assert "Knight" in parsed
    assert "Little Prince" in parsed


def test_build_cards_db_main_cli(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Verify build_cards_db.main builds JSON and returns exit code 0."""

    from src.env import build_cards_db

    out_path = tmp_path / "cards.json"
    monkeypatch.setattr(build_cards_db, "ENRICHED_CARDS_PATH", out_path)
    assert build_cards_db.main() == 0
    assert out_path.exists()
