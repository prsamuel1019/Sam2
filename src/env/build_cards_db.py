"""Parse the Kaggle Clash Royale card CSV and enrich with verified game mechanics."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

# Movement speeds in Clash Royale (tiles per second approximation)
SPEED_VERY_SLOW = 0.85
SPEED_SLOW = 1.05
SPEED_MEDIUM = 1.50
SPEED_FAST = 2.25
SPEED_VERY_FAST = 3.00

# Enriched card mechanics for simulator & state features.
# Stats verified at Tournament Standard (Level 11) alongside CSV HP/damage.
CARD_MECHANICS: dict[str, dict[str, Any]] = {
    "Skeletons": dict(card_type="troop", count=3, hit_speed=1.0, speed=SPEED_FAST, range=0.5, is_flying=False, targets="ground", splash_radius=0.0, role="swarm"),
    "Ice Spirit": dict(card_type="troop", count=1, hit_speed=1.0, speed=SPEED_VERY_FAST, range=2.5, is_flying=False, targets="air_and_ground", splash_radius=1.5, stun_duration=1.2, is_kamikaze=True, role="swarm"),
    "Goblins": dict(card_type="troop", count=3, hit_speed=1.1, speed=SPEED_VERY_FAST, range=0.5, is_flying=False, targets="ground", splash_radius=0.0, role="swarm"),
    "Spear Goblins": dict(card_type="troop", count=3, hit_speed=1.7, speed=SPEED_VERY_FAST, range=5.0, is_flying=False, targets="air_and_ground", splash_radius=0.0, role="ranged"),
    "Zap": dict(card_type="spell", count=1, hit_speed=0.0, speed=0.0, range=0.0, is_flying=False, targets="air_and_ground", splash_radius=2.5, stun_duration=0.5, tower_mult=0.3, role="spell"),
    "Bats": dict(card_type="troop", count=5, hit_speed=1.1, speed=SPEED_VERY_FAST, range=1.2, is_flying=True, targets="air_and_ground", splash_radius=0.0, role="swarm"),
    "Fire Spirits": dict(card_type="troop", count=1, hit_speed=1.0, speed=SPEED_VERY_FAST, range=2.0, is_flying=False, targets="air_and_ground", splash_radius=2.3, is_kamikaze=True, role="splash"),
    "Giant Snowball": dict(card_type="spell", count=1, hit_speed=0.0, speed=0.0, range=0.0, is_flying=False, targets="air_and_ground", splash_radius=2.5, stun_duration=0.3, tower_mult=0.3, role="spell"),
    "Ice Golem": dict(card_type="troop", count=1, hit_speed=2.5, speed=SPEED_SLOW, range=0.8, is_flying=False, targets="buildings", splash_radius=0.0, role="mini_tank"),
    "Wall Breakers": dict(card_type="troop", count=2, hit_speed=1.0, speed=SPEED_VERY_FAST, range=0.5, is_flying=False, targets="buildings", splash_radius=1.5, is_kamikaze=True, role="win_con"),
    "The Log": dict(card_type="spell", count=1, hit_speed=0.0, speed=0.0, range=0.0, is_flying=False, targets="ground", splash_radius=2.8, tower_mult=0.2, role="spell"),
    "Archers": dict(card_type="troop", count=2, hit_speed=0.9, speed=SPEED_MEDIUM, range=5.0, is_flying=False, targets="air_and_ground", splash_radius=0.0, role="ranged"),
    "Arrows": dict(card_type="spell", count=1, hit_speed=0.0, speed=0.0, range=0.0, is_flying=False, targets="air_and_ground", splash_radius=3.5, tower_mult=0.3, role="spell"),
    "Knight": dict(card_type="troop", count=1, hit_speed=1.2, speed=SPEED_MEDIUM, range=1.2, is_flying=False, targets="ground", splash_radius=0.0, role="mini_tank"),
    "Minions": dict(card_type="troop", count=3, hit_speed=1.2, speed=SPEED_FAST, range=2.5, is_flying=True, targets="air_and_ground", splash_radius=0.0, role="swarm"),
    "Bomber": dict(card_type="troop", count=1, hit_speed=1.8, speed=SPEED_MEDIUM, range=4.5, is_flying=False, targets="ground", splash_radius=1.5, role="splash"),
    "Cannon": dict(card_type="building", count=1, hit_speed=1.0, speed=0.0, range=5.5, is_flying=False, targets="ground", splash_radius=0.0, lifetime=30.0, role="building"),
    "Goblin Gang": dict(card_type="troop", count=5, hit_speed=1.2, speed=SPEED_VERY_FAST, range=2.5, is_flying=False, targets="air_and_ground", splash_radius=0.0, role="swarm"),
    "Mega Minion": dict(card_type="troop", count=1, hit_speed=1.5, speed=SPEED_MEDIUM, range=1.6, is_flying=True, targets="air_and_ground", splash_radius=0.0, role="ranged"),
    "Dart Goblin": dict(card_type="troop", count=1, hit_speed=0.7, speed=SPEED_VERY_FAST, range=6.5, is_flying=False, targets="air_and_ground", splash_radius=0.0, role="ranged"),
    "Skeleton Army": dict(card_type="troop", count=15, hit_speed=1.1, speed=SPEED_FAST, range=0.5, is_flying=False, targets="ground", splash_radius=0.0, role="swarm"),
    "Goblin Barrel": dict(card_type="troop", count=3, hit_speed=1.1, speed=SPEED_VERY_FAST, range=0.5, is_flying=False, targets="ground", splash_radius=0.0, anywhere_deploy=True, role="win_con"),
    "Guards": dict(card_type="troop", count=3, hit_speed=1.0, speed=SPEED_FAST, range=1.6, is_flying=False, targets="ground", splash_radius=0.0, role="swarm"),
    "Miner": dict(card_type="troop", count=1, hit_speed=1.2, speed=SPEED_FAST, range=1.2, is_flying=False, targets="ground", splash_radius=0.0, anywhere_deploy=True, role="win_con"),
    "Princess": dict(card_type="troop", count=1, hit_speed=3.0, speed=SPEED_MEDIUM, range=9.0, is_flying=False, targets="air_and_ground", splash_radius=2.5, role="ranged"),
    "Ice Wizard": dict(card_type="troop", count=1, hit_speed=1.7, speed=SPEED_MEDIUM, range=5.5, is_flying=False, targets="air_and_ground", splash_radius=1.5, role="splash"),
    "Bandit": dict(card_type="troop", count=1, hit_speed=1.0, speed=SPEED_FAST, range=1.2, is_flying=False, targets="ground", splash_radius=0.0, role="mini_tank"),
    "Royal Ghost": dict(card_type="troop", count=1, hit_speed=1.8, speed=SPEED_FAST, range=1.2, is_flying=False, targets="ground", splash_radius=1.0, role="mini_tank"),
    "Mortar": dict(card_type="building", count=1, hit_speed=5.0, speed=0.0, range=11.5, is_flying=False, targets="ground", splash_radius=2.0, lifetime=30.0, role="building"),
    "Tesla": dict(card_type="building", count=1, hit_speed=1.1, speed=0.0, range=5.5, is_flying=False, targets="air_and_ground", splash_radius=0.0, lifetime=30.0, role="building"),
    "Fireball": dict(card_type="spell", count=1, hit_speed=0.0, speed=0.0, range=0.0, is_flying=False, targets="air_and_ground", splash_radius=2.5, tower_mult=0.3, role="spell"),
    "Mini P.E.K.K.A": dict(card_type="troop", count=1, hit_speed=1.6, speed=SPEED_FAST, range=0.8, is_flying=False, targets="ground", splash_radius=0.0, role="mini_tank"),
    "Musketeer": dict(card_type="troop", count=1, hit_speed=1.0, speed=SPEED_MEDIUM, range=6.0, is_flying=False, targets="air_and_ground", splash_radius=0.0, role="ranged"),
    "Hog Rider": dict(card_type="troop", count=1, hit_speed=1.6, speed=SPEED_VERY_FAST, range=0.8, is_flying=False, targets="buildings", splash_radius=0.0, role="win_con"),
    "Valkyrie": dict(card_type="troop", count=1, hit_speed=1.5, speed=SPEED_MEDIUM, range=1.2, is_flying=False, targets="ground", splash_radius=2.0, role="splash"),
    "Battle Ram": dict(card_type="troop", count=1, hit_speed=1.0, speed=SPEED_FAST, range=0.8, is_flying=False, targets="buildings", splash_radius=0.0, role="win_con"),
    "Flying Machine": dict(card_type="troop", count=1, hit_speed=1.1, speed=SPEED_FAST, range=6.0, is_flying=True, targets="air_and_ground", splash_radius=0.0, role="ranged"),
    "Bomb Tower": dict(card_type="building", count=1, hit_speed=1.8, speed=0.0, range=6.0, is_flying=False, targets="ground", splash_radius=2.0, lifetime=30.0, role="building"),
    "Baby Dragon": dict(card_type="troop", count=1, hit_speed=1.5, speed=SPEED_FAST, range=3.5, is_flying=True, targets="air_and_ground", splash_radius=1.5, role="splash"),
    "Hunter": dict(card_type="troop", count=1, hit_speed=2.2, speed=SPEED_MEDIUM, range=4.0, is_flying=False, targets="air_and_ground", splash_radius=0.0, role="ranged"),
    "Poison": dict(card_type="spell", count=1, hit_speed=0.0, speed=0.0, range=0.0, is_flying=False, targets="air_and_ground", splash_radius=3.5, tower_mult=0.3, role="spell"),
    "Dark Prince": dict(card_type="troop", count=1, hit_speed=1.3, speed=SPEED_FAST, range=1.2, is_flying=False, targets="ground", splash_radius=1.4, role="mini_tank"),
    "Magic Archer": dict(card_type="troop", count=1, hit_speed=1.1, speed=SPEED_MEDIUM, range=7.0, is_flying=False, targets="air_and_ground", splash_radius=0.8, role="ranged"),
    "Lumberjack": dict(card_type="troop", count=1, hit_speed=0.8, speed=SPEED_VERY_FAST, range=0.8, is_flying=False, targets="ground", splash_radius=0.0, role="mini_tank"),
    "Electro Wizard": dict(card_type="troop", count=1, hit_speed=1.8, speed=SPEED_FAST, range=5.0, is_flying=False, targets="air_and_ground", splash_radius=1.0, stun_duration=0.5, role="ranged"),
    "Barbarians": dict(card_type="troop", count=5, hit_speed=1.3, speed=SPEED_MEDIUM, range=0.8, is_flying=False, targets="ground", splash_radius=0.0, role="swarm"),
    "Minion Horde": dict(card_type="troop", count=6, hit_speed=1.2, speed=SPEED_FAST, range=2.5, is_flying=True, targets="air_and_ground", splash_radius=0.0, role="swarm"),
    "Giant": dict(card_type="troop", count=1, hit_speed=1.5, speed=SPEED_SLOW, range=1.2, is_flying=False, targets="buildings", splash_radius=0.0, role="tank"),
    "Inferno Tower": dict(card_type="building", count=1, hit_speed=0.4, speed=0.0, range=6.0, is_flying=False, targets="air_and_ground", splash_radius=0.0, lifetime=30.0, role="building"),
    "Wizard": dict(card_type="troop", count=1, hit_speed=1.4, speed=SPEED_MEDIUM, range=5.5, is_flying=False, targets="air_and_ground", splash_radius=1.5, role="splash"),
    "Royal Hogs": dict(card_type="troop", count=4, hit_speed=1.2, speed=SPEED_VERY_FAST, range=0.8, is_flying=False, targets="buildings", splash_radius=0.0, role="win_con"),
    "Prince": dict(card_type="troop", count=1, hit_speed=1.4, speed=SPEED_FAST, range=1.6, is_flying=False, targets="ground", splash_radius=0.0, role="mini_tank"),
    "Witch": dict(card_type="troop", count=1, hit_speed=1.1, speed=SPEED_MEDIUM, range=5.5, is_flying=False, targets="air_and_ground", splash_radius=1.2, role="splash"),
    "Balloon": dict(card_type="troop", count=1, hit_speed=2.0, speed=SPEED_MEDIUM, range=0.5, is_flying=True, targets="buildings", splash_radius=0.0, role="win_con"),
    "Bowler": dict(card_type="troop", count=1, hit_speed=2.5, speed=SPEED_SLOW, range=4.0, is_flying=False, targets="ground", splash_radius=1.5, role="splash"),
    "Executioner": dict(card_type="troop", count=1, hit_speed=2.4, speed=SPEED_MEDIUM, range=4.5, is_flying=False, targets="air_and_ground", splash_radius=1.5, role="splash"),
    "Royal Giant": dict(card_type="troop", count=1, hit_speed=1.7, speed=SPEED_SLOW, range=5.0, is_flying=False, targets="buildings", splash_radius=0.0, role="tank"),
    "Elite Barbarians": dict(card_type="troop", count=2, hit_speed=1.4, speed=SPEED_VERY_FAST, range=1.2, is_flying=False, targets="ground", splash_radius=0.0, role="mini_tank"),
    "Rocket": dict(card_type="spell", count=1, hit_speed=0.0, speed=0.0, range=0.0, is_flying=False, targets="air_and_ground", splash_radius=2.0, tower_mult=0.3, role="spell"),
    "Giant Skeleton": dict(card_type="troop", count=1, hit_speed=1.5, speed=SPEED_MEDIUM, range=0.8, is_flying=False, targets="ground", splash_radius=0.0, role="tank"),
    "Lightning": dict(card_type="spell", count=1, hit_speed=0.0, speed=0.0, range=0.0, is_flying=False, targets="air_and_ground", splash_radius=3.5, tower_mult=0.3, stun_duration=0.5, role="spell"),
    "Goblin Giant": dict(card_type="troop", count=1, hit_speed=1.5, speed=SPEED_MEDIUM, range=1.2, is_flying=False, targets="buildings", splash_radius=0.0, role="tank"),
    "P.E.K.K.A": dict(card_type="troop", count=1, hit_speed=1.8, speed=SPEED_SLOW, range=1.2, is_flying=False, targets="ground", splash_radius=0.0, role="tank"),
    "Lava Hound": dict(card_type="troop", count=1, hit_speed=1.3, speed=SPEED_SLOW, range=3.5, is_flying=True, targets="buildings", splash_radius=0.0, role="tank"),
    "Mega Knight": dict(card_type="troop", count=1, hit_speed=1.7, speed=SPEED_MEDIUM, range=1.2, is_flying=False, targets="ground", splash_radius=1.6, role="tank"),
    "Golem": dict(card_type="troop", count=1, hit_speed=2.5, speed=SPEED_SLOW, range=1.2, is_flying=False, targets="buildings", splash_radius=0.0, role="tank"),
}

# Cards released after the Kaggle CSV snapshot (verified Tournament Standard Level 11 stats)
SUPPLEMENTAL_CARDS: list[dict[str, Any]] = [
    dict(id=95, key="Firecracker", name="Firecracker", elixir=3, hp=304, dmg=215, card_type="troop", count=1, hit_speed=3.0, speed=SPEED_FAST, range=6.0, is_flying=False, targets="air_and_ground", splash_radius=1.8, role="splash"),
    dict(id=96, key="ElectroGiant", name="Electro Giant", elixir=7, hp=3952, dmg=184, card_type="troop", count=1, hit_speed=2.1, speed=SPEED_SLOW, range=1.2, is_flying=False, targets="buildings", splash_radius=0.0, role="tank"),
    dict(id=97, key="MotherWitch", name="Mother Witch", elixir=4, hp=529, dmg=133, card_type="troop", count=1, hit_speed=1.0, speed=SPEED_MEDIUM, range=5.5, is_flying=False, targets="air_and_ground", splash_radius=0.0, role="ranged"),
    dict(id=98, key="GoblinDrill", name="Goblin Drill", elixir=4, hp=1313, dmg=84, card_type="building", count=1, hit_speed=1.1, speed=0.0, range=0.8, is_flying=False, targets="ground", splash_radius=0.0, lifetime=9.0, anywhere_deploy=True, role="win_con"),
    dict(id=99, key="ElectroSpirit", name="Electro Spirit", elixir=1, hp=215, dmg=99, card_type="troop", count=1, hit_speed=1.0, speed=SPEED_VERY_FAST, range=2.5, is_flying=False, targets="air_and_ground", splash_radius=2.0, stun_duration=0.5, is_kamikaze=True, role="swarm"),
    dict(id=100, key="HealSpirit", name="Heal Spirit", elixir=1, hp=215, dmg=110, card_type="troop", count=1, hit_speed=1.0, speed=SPEED_VERY_FAST, range=2.5, is_flying=False, targets="air_and_ground", splash_radius=2.5, is_kamikaze=True, role="swarm"),
    dict(id=101, key="Phoenix", name="Phoenix", elixir=4, hp=1052, dmg=217, card_type="troop", count=1, hit_speed=1.0, speed=SPEED_FAST, range=1.6, is_flying=True, targets="air_and_ground", splash_radius=0.0, role="mini_tank"),
    dict(id=102, key="LittlePrince", name="Little Prince", elixir=3, hp=698, dmg=104, card_type="troop", count=1, hit_speed=0.8, speed=SPEED_MEDIUM, range=5.5, is_flying=False, targets="air_and_ground", splash_radius=0.0, role="ranged"),
    dict(id=103, key="ArcherQueen", name="Archer Queen", elixir=5, hp=800, dmg=154, card_type="troop", count=1, hit_speed=1.2, speed=SPEED_MEDIUM, range=5.0, is_flying=False, targets="air_and_ground", splash_radius=0.0, role="ranged"),
    dict(id=104, key="GoldenKnight", name="Golden Knight", elixir=4, hp=2000, dmg=182, card_type="troop", count=1, hit_speed=0.9, speed=SPEED_MEDIUM, range=1.2, is_flying=False, targets="ground", splash_radius=0.0, role="mini_tank"),
    dict(id=105, key="SkeletonKing", name="Skeleton King", elixir=4, hp=2300, dmg=180, card_type="troop", count=1, hit_speed=1.6, speed=SPEED_MEDIUM, range=1.2, is_flying=False, targets="ground", splash_radius=1.5, role="mini_tank"),
    dict(id=106, key="MightyMiner", name="Mighty Miner", elixir=4, hp=2040, dmg=150, card_type="troop", count=1, hit_speed=0.4, speed=SPEED_MEDIUM, range=1.6, is_flying=False, targets="ground", splash_radius=0.0, role="mini_tank"),
    dict(id=107, key="Monk", name="Monk", elixir=5, hp=2000, dmg=175, card_type="troop", count=1, hit_speed=0.8, speed=SPEED_MEDIUM, range=1.2, is_flying=False, targets="ground", splash_radius=0.0, role="mini_tank"),
    dict(id=108, key="BattleHealer", name="Battle Healer", elixir=4, hp=1920, dmg=268, card_type="troop", count=1, hit_speed=1.5, speed=SPEED_MEDIUM, range=1.6, is_flying=False, targets="ground", splash_radius=0.0, role="mini_tank"),
    dict(id=109, key="RoyalDelivery", name="Royal Delivery", elixir=3, hp=384, dmg=650, card_type="spell", count=1, hit_speed=0.0, speed=0.0, range=0.0, is_flying=False, targets="air_and_ground", splash_radius=3.0, tower_mult=0.0, role="spell"),
    dict(id=110, key="SkeletonDragons", name="Skeleton Dragons", elixir=4, hp=560, dmg=151, card_type="troop", count=2, hit_speed=1.9, speed=SPEED_FAST, range=3.5, is_flying=True, targets="air_and_ground", splash_radius=1.2, role="splash"),
]


def _safe_float(val: str | None) -> float:
    """Parse an optional CSV numeric cell into float, returning 0.0 when invalid."""
    if not val or not val.strip():
        return 0.0
    try:
        return float(val)
    except ValueError:
        return 0.0


def build_enriched_database(csv_path: Path, out_path: Path) -> dict[str, dict[str, Any]]:
    """Parse raw Clash Royale CSV stats and emit enriched JSON card mechanics."""
    cards: dict[str, dict[str, Any]] = {}
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            name = (row.get("name") or "").strip()
            elixir = int(_safe_float(row.get("elixir")))
            if not name or elixir <= 0:
                continue

            # Prefer Tournament Standard Level 11, fallback to highest non-zero level <= 11 then > 11
            hp = _safe_float(row.get("hitpoints11"))
            dmg = _safe_float(row.get("damage11"))
            if hp <= 0 and dmg <= 0:
                for lvl in [9, 10, 12, 13, 14, 6, 3, 1]:
                    hp_try = _safe_float(row.get(f"hitpoints{lvl}"))
                    dmg_try = _safe_float(row.get(f"damage{lvl}"))
                    if hp_try > 0 or dmg_try > 0:
                        scale = 1.1 ** (11 - lvl)
                        hp = round(hp_try * scale, 1)
                        dmg = round(dmg_try * scale, 1)
                        break

            mech = CARD_MECHANICS.get(name)
            if mech is None:
                # Sensible fallback for secondary cards not in core mechanics table
                mech = dict(
                    card_type="troop" if hp > 0 else "spell",
                    count=1,
                    hit_speed=1.3 if hp > 0 else 0.0,
                    speed=SPEED_MEDIUM if hp > 0 else 0.0,
                    range=1.2 if hp > 0 else 0.0,
                    is_flying=False,
                    targets="ground" if hp > 0 else "air_and_ground",
                    splash_radius=0.0 if hp > 0 else 2.5,
                    tower_mult=1.0 if hp > 0 else 0.3,
                    role="mini_tank" if hp > 0 else "spell",
                )

            count = max(1, int(mech["count"]))
            # CSV stores combined swarm damage for multi-unit cards (e.g. Skeletons, Archers, Skarmy)
            per_unit_damage = round(dmg / count, 1) if mech["card_type"] != "spell" else round(dmg, 1)
            hit_speed = float(mech["hit_speed"])
            dps = round(per_unit_damage / hit_speed, 1) if hit_speed > 0 else 0.0

            cards[name] = {
                "id": int(row["idx"]),
                "key": row["key"].strip(),
                "name": name,
                "elixir": elixir,
                "hp_per_unit": round(hp, 1),
                "total_hp": round(hp * count, 1),
                "damage_per_unit": per_unit_damage,
                "total_damage": round(dmg, 1),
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

    for sc in SUPPLEMENTAL_CARDS:
        if sc["name"] in cards:
            continue
        count = max(1, int(sc["count"]))
        hp = float(sc["hp"])
        dmg = float(sc["dmg"])
        hit_speed = float(sc["hit_speed"])
        dps = round(dmg / hit_speed, 1) if hit_speed > 0 else 0.0
        cards[sc["name"]] = {
            "id": int(sc["id"]),
            "key": sc["key"],
            "name": sc["name"],
            "elixir": int(sc["elixir"]),
            "hp_per_unit": round(hp, 1),
            "total_hp": round(hp * count, 1),
            "damage_per_unit": round(dmg, 1),
            "total_damage": round(dmg * count, 1),
            "dps_per_unit": dps,
            "total_dps": round(dps * count, 1),
            "count": count,
            "card_type": sc["card_type"],
            "hit_speed": hit_speed,
            "speed": float(sc["speed"]),
            "range": float(sc["range"]),
            "is_flying": bool(sc["is_flying"]),
            "targets": sc["targets"],
            "splash_radius": float(sc.get("splash_radius", 0.0)),
            "stun_duration": float(sc.get("stun_duration", 0.0)),
            "lifetime": float(sc.get("lifetime", 0.0)),
            "tower_mult": float(sc.get("tower_mult", 1.0)),
            "anywhere_deploy": bool(sc.get("anywhere_deploy", False)),
            "is_kamikaze": bool(sc.get("is_kamikaze", False)),
            "role": sc["role"],
        }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(cards, indent=2), encoding="utf-8")
    return cards


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    csv_file = root / "data" / "clash_royale_cards_raw.csv"
    json_file = root / "data" / "cards_enriched.json"
    db = build_enriched_database(csv_file, json_file)
    print(f"Built enriched database with {len(db)} cards -> {json_file}")
