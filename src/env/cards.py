"""Card database loader and normalized feature utilities."""

from __future__ import annotations

import functools
import json
from typing import cast

import numpy as np

from src.config import ENRICHED_CARDS_PATH, RAW_CARDS_CSV_PATH
from src.env.build_cards_db import CardEntry, build_enriched_database

RAW_CSV_PATH = RAW_CARDS_CSV_PATH
ENRICHED_JSON_PATH = ENRICHED_CARDS_PATH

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

CardStats = CardEntry


def load_card_db() -> dict[str, CardStats]:
    """Load the enriched 110-card database from JSON, rebuilding from CSV if missing."""
    if not ENRICHED_JSON_PATH.exists():
        return build_enriched_database(RAW_CSV_PATH, ENRICHED_JSON_PATH)
    raw = json.loads(ENRICHED_JSON_PATH.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise TypeError("Enriched card database JSON must be an object")
    required = {"name", "elixir", "card_type", "role", "hp_per_unit", "damage_per_unit"}
    out: dict[str, CardStats] = {}
    for k, v in raw.items():
        if not isinstance(v, dict) or not required.issubset(v):
            raise ValueError(f"Malformed card entry for key {k!r} in {ENRICHED_JSON_PATH}")
        out[str(k)] = cast("CardStats", v)
    return out


@functools.cache
def get_card_db() -> dict[str, CardStats]:
    """Return cached enriched 110-card database without reading disk on module import."""
    return load_card_db()


def get_card(name: str) -> CardStats:
    """Return enriched stats dictionary for the given card name."""
    db = get_card_db()
    if name not in db:
        raise KeyError(f"Unknown card '{name}'. Available count: {len(db)}")
    return db[name]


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
