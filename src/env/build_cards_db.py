"""Parse the Kaggle Clash Royale card CSV and enrich with verified game mechanics."""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
from typing import Any

from src.config import CARD_MECHANICS_PATH, ENRICHED_CARDS_PATH, RAW_CARDS_CSV_PATH

logger = logging.getLogger(__name__)

SPEED_MEDIUM = 1.50
FALLBACK_LEVELS: tuple[int, ...] = (9, 10, 12, 13, 14, 6, 3, 1)


def _load_mechanics_config(
    config_path: Path = CARD_MECHANICS_PATH,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Load enriched card mechanics and supplemental cards from JSON."""
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    return dict(payload["card_mechanics"]), list(payload["supplemental_cards"])


CARD_MECHANICS, SUPPLEMENTAL_CARDS = _load_mechanics_config()


def _safe_float(val: str | None) -> float:
    """Parse an optional CSV numeric cell into float, returning 0.0 when invalid."""
    if not val or not val.strip():
        return 0.0
    try:
        return float(val)
    except ValueError:
        return 0.0


def _resolve_level_stats(row: dict[str, str]) -> tuple[float, float]:
    """Extract Level 11 stats or scale from the nearest available card level."""
    hp = _safe_float(row.get("hitpoints11"))
    dmg = _safe_float(row.get("damage11"))
    if hp > 0 or dmg > 0:
        return hp, dmg
    for lvl in FALLBACK_LEVELS:
        hp_try = _safe_float(row.get(f"hitpoints{lvl}"))
        dmg_try = _safe_float(row.get(f"damage{lvl}"))
        if hp_try > 0 or dmg_try > 0:
            scale = 1.1 ** (11 - lvl)
            return round(hp_try * scale, 1), round(dmg_try * scale, 1)
    return 0.0, 0.0


def _fallback_mechanics(hp: float) -> dict[str, Any]:
    """Return sensible fallback mechanics for cards omitted from CARD_MECHANICS."""
    is_troop = hp > 0
    return {
        "card_type": "troop" if is_troop else "spell",
        "count": 1,
        "hit_speed": 1.3 if is_troop else 0.0,
        "speed": SPEED_MEDIUM if is_troop else 0.0,
        "range": 1.2 if is_troop else 0.0,
        "is_flying": False,
        "targets": "ground" if is_troop else "air_and_ground",
        "splash_radius": 0.0 if is_troop else 2.5,
        "tower_mult": 1.0 if is_troop else 0.3,
        "role": "mini_tank" if is_troop else "spell",
    }


def _build_card_entry(
    base: tuple[int, str, str, int, float, float, float],
    mech: dict[str, Any],
) -> dict[str, Any]:
    """Assemble the canonical enriched card schema dictionary."""
    card_id, key, name, elixir, hp, per_unit_dmg, total_dmg = base
    count = max(1, int(mech["count"]))
    hit_speed = float(mech["hit_speed"])
    dps = round(per_unit_dmg / hit_speed, 1) if hit_speed > 0 else 0.0
    return {
        "id": card_id,
        "key": key,
        "name": name,
        "elixir": elixir,
        "hp_per_unit": round(hp, 1),
        "total_hp": round(hp * count, 1),
        "damage_per_unit": round(per_unit_dmg, 1),
        "total_damage": round(total_dmg, 1),
        "dps_per_unit": dps,
        "total_dps": round(dps * count, 1),
        "count": count,
        "card_type": mech["card_type"],
        "hit_speed": hit_speed,
        "speed": float(mech["speed"]),
        "range": float(mech["range"]),
        "is_flying": bool(mech["is_flying"]),
        "targets": mech["targets"],
        "splash_radius": float(mech.get("splash_radius", 0.0)),
        "stun_duration": float(mech.get("stun_duration", 0.0)),
        "lifetime": float(mech.get("lifetime", 0.0)),
        "tower_mult": float(mech.get("tower_mult", 1.0)),
        "anywhere_deploy": bool(mech.get("anywhere_deploy", False)),
        "is_kamikaze": bool(mech.get("is_kamikaze", False)),
        "role": mech["role"],
    }


def enrich_card(row: dict[str, str], name: str, elixir: int) -> dict[str, Any]:
    """Combine raw CSV stats with verified combat mechanics for one card."""
    hp, dmg = _resolve_level_stats(row)
    mech = CARD_MECHANICS.get(name) or _fallback_mechanics(hp)
    count = max(1, int(mech["count"]))
    per_unit_dmg = round(dmg / count, 1) if mech["card_type"] != "spell" else round(dmg, 1)
    return _build_card_entry(
        (int(row["idx"]), row["key"].strip(), name, elixir, hp, per_unit_dmg, dmg),
        mech,
    )


def load_raw(csv_path: Path) -> list[dict[str, str]]:
    """Read raw CSV card rows from csv_path."""
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def apply_supplemental(cards: dict[str, dict[str, Any]]) -> None:
    """Insert supplemental Clash Royale cards missing from the base CSV."""
    for sc in SUPPLEMENTAL_CARDS:
        name = str(sc["name"])
        if name in cards:
            continue
        count = max(1, int(sc["count"]))
        dmg = float(sc["dmg"])
        cards[name] = _build_card_entry(
            (int(sc["id"]), str(sc["key"]), name, int(sc["elixir"]), float(sc["hp"]), dmg, dmg * count),
            sc,
        )


def write_db(cards: dict[str, dict[str, Any]], out_path: Path) -> None:
    """Serialize enriched card database dictionary to JSON."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(cards, indent=2), encoding="utf-8")


def build_enriched_database(csv_path: Path, out_path: Path) -> dict[str, dict[str, Any]]:
    """Parse raw Clash Royale CSV stats and emit enriched JSON card mechanics."""
    cards: dict[str, dict[str, Any]] = {}
    for row in load_raw(csv_path):
        name = (row.get("name") or "").strip()
        elixir = int(_safe_float(row.get("elixir")))
        if name and elixir > 0:
            cards[name] = enrich_card(row, name, elixir)
    apply_supplemental(cards)
    write_db(cards, out_path)
    return cards


if __name__ == "__main__":  # pragma: no cover
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    db = build_enriched_database(RAW_CARDS_CSV_PATH, ENRICHED_CARDS_PATH)
    logger.info("Built enriched database with %d cards -> %s", len(db), ENRICHED_CARDS_PATH)
