"""Card database loader and normalized feature utilities."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from src.env.build_cards_db import build_enriched_database

ROOT_DIR = Path(__file__).resolve().parents[2]
RAW_CSV_PATH = ROOT_DIR / "data" / "clash_royale_cards_raw.csv"
ENRICHED_JSON_PATH = ROOT_DIR / "data" / "cards_enriched.json"

PLAYER_DEFAULT_DECK: list[str] = [
    "Giant",
    "Mini P.E.K.K.A",
    "Musketeer",
    "Knight",
    "Archers",
    "Minions",
    "Arrows",
    "Fireball",
]

OPPONENT_DECK_POOL: dict[str, list[str]] = {
    "training_camp": [
        "Giant",
        "Knight",
        "Archers",
        "Arrows",
        "Fireball",
        "Bomber",
        "Minions",
        "Prince",
    ],
    "beatdown": [
        "Giant",
        "Witch",
        "Baby Dragon",
        "Mini P.E.K.K.A",
        "Skeleton Army",
        "Arrows",
        "Musketeer",
        "Bomber",
    ],
    "hog_cycle": [
        "Hog Rider",
        "Musketeer",
        "Knight",
        "Skeletons",
        "Cannon",
        "Fireball",
        "Zap",
        "Ice Spirit",
    ],
    "bridge_spam": [
        "Prince",
        "Dark Prince",
        "Bandit",
        "Minions",
        "Zap",
        "Fireball",
        "Goblin Gang",
        "Dart Goblin",
    ],
}

CARD_FEATURE_DIM = 10
CardStats = dict[str, Any]  # JSON card schema boundary


def load_card_db() -> dict[str, dict[str, Any]]:
    """Load the enriched 110-card database from JSON, rebuilding from CSV if missing."""
    if not ENRICHED_JSON_PATH.exists():
        return build_enriched_database(RAW_CSV_PATH, ENRICHED_JSON_PATH)
    raw = json.loads(ENRICHED_JSON_PATH.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise TypeError("Enriched card database JSON must be an object")
    return {str(k): dict(v) for k, v in raw.items()}


CARD_DB: dict[str, dict[str, Any]] = load_card_db()


def get_card(name: str) -> dict[str, Any]:
    """Return enriched stats dictionary for the given card name."""
    if name not in CARD_DB:
        raise KeyError(f"Unknown card '{name}'. Available count: {len(CARD_DB)}")
    return CARD_DB[name]


def card_feature_vector(name: str) -> np.ndarray:
    """Return a 10-element normalized numeric stat vector describing a card's powers."""
    c = get_card(name)
    return np.array(
        [
            c["elixir"] / 10.0,
            min(c["hp_per_unit"] / 4500.0, 1.5),
            min(c["total_hp"] / 4500.0, 1.5),
            min(c["total_dps"] / 600.0, 1.5),
            min(c["total_damage"] / 1500.0, 1.5),
            c["range"] / 8.0,
            c["speed"] / 3.0,
            1.0 if c["is_flying"] else 0.0,
            1.0 if c["splash_radius"] > 0.0 else 0.0,
            1.0 if c["card_type"] == "spell" else 0.0,
        ],
        dtype=np.float32,
    )
