"""Card spawning, deck initialization, and 4-card hand cycling."""

from __future__ import annotations

import math

import numpy as np

from src.env.cards import CardStats, get_card
from src.env.sim.constants import (
    ARENA_MAX_X,
    ARENA_MAX_Y,
    ARENA_MIN_COORD,
    BASE_SIGHT_RANGE,
    DEFAULT_ATTACK_CD,
    DEFAULT_DEPLOY_DELAY,
    GIANT_SIGHT_RANGE,
    HAND_SIZE,
    HEAVY_TANK_SIGHT_RANGE,
    HOG_SIGHT_RANGE,
    LARGE_SPREAD,
    MIN_HIT_SPEED,
    MIN_RANGE,
    MIN_SPELL_RADIUS,
    MIN_UNIT_HP,
    SIGHT_RANGE_PAD,
    SMALL_SPREAD,
    SPELL_TIMER,
    SWARM_SPREAD_THRESHOLD,
)
from src.env.sim.entities import PendingSpell, SimEntity


def init_deck(deck: list[str], rng: np.random.Generator) -> tuple[list[str], list[str]]:
    """Shuffle an 8-card deck into a 4-card starting hand and 4-card queue."""
    shuffled = list(deck)
    rng.shuffle(shuffled)
    return shuffled[:HAND_SIZE], shuffled[HAND_SIZE:]


def _compute_sight_range(card_name: str, card: CardStats) -> float:
    """Return card-specific sight range matching Clash Royale aggro mechanics."""
    if card_name == "Hog Rider":
        return HOG_SIGHT_RANGE
    if card_name in ("Giant", "Royal Giant"):
        return GIANT_SIGHT_RANGE
    if card_name in ("Golem", "Lava Hound"):
        return HEAVY_TANK_SIGHT_RANGE
    return max(BASE_SIGHT_RANGE, float(card["range"]) + SIGHT_RANGE_PAD)


def spawn_unit_entities(
    team: int,
    card_name: str,
    card: CardStats,
    pos: tuple[float, float],
    next_uid: int,
) -> tuple[list[SimEntity], int]:
    """Create one or more SimEntity instances arranged in a spawn ring."""
    x, y = pos
    count = int(card["count"])
    sight = _compute_sight_range(card_name, card)
    spread = 0.0 if count == 1 else (SMALL_SPREAD if count <= SWARM_SPREAD_THRESHOLD else LARGE_SPREAD)
    spawned: list[SimEntity] = []
    for i in range(count):
        angle = (2.0 * math.pi * i) / max(count, 1)
        ux = float(np.clip(x + math.cos(angle) * spread, ARENA_MIN_COORD, ARENA_MAX_X))
        uy = float(np.clip(y + math.sin(angle) * spread, ARENA_MIN_COORD, ARENA_MAX_Y))
        hp = max(float(card["hp_per_unit"]), MIN_UNIT_HP)
        spawned.append(
            SimEntity(
                uid=next_uid,
                team=team,
                name=card_name,
                x=ux,
                y=uy,
                hp=hp,
                max_hp=hp,
                damage=float(card["damage_per_unit"]),
                hit_speed=max(float(card["hit_speed"]), MIN_HIT_SPEED),
                speed=float(card["speed"]),
                range=max(float(card["range"]), MIN_RANGE),
                is_flying=bool(card["is_flying"]),
                targets=str(card["targets"]),
                splash_radius=float(card["splash_radius"]),
                stun_duration=float(card["stun_duration"]),
                is_building=(card["card_type"] == "building"),
                lifetime=float(card["lifetime"]),
                is_kamikaze=bool(card["is_kamikaze"]),
                sight_range=sight,
                deploy_timer=DEFAULT_DEPLOY_DELAY,
                attack_cd=DEFAULT_ATTACK_CD,
            )
        )
        next_uid += 1
    return spawned, next_uid


def build_pending_spell(team: int, card_name: str, card: CardStats, x: float, y: float) -> PendingSpell:
    """Create a PendingSpell instance from enriched card stats."""
    return PendingSpell(
        team=team,
        name=card_name,
        x=x,
        y=y,
        damage=float(card["total_damage"]),
        tower_damage=float(card["total_damage"]) * float(card["tower_mult"]),
        radius=max(float(card["splash_radius"]), MIN_SPELL_RADIUS),
        targets=str(card["targets"]),
        stun_duration=float(card["stun_duration"]),
        timer=SPELL_TIMER,
    )


def cycle_hand_slot(hand: list[str], queue: list[str], slot: int) -> bool:
    """Validate slot and rotate played card to the back of queue."""
    if slot < 0 or slot >= len(hand):
        return False
    cname = hand[slot]
    queue.append(cname)
    hand[slot] = queue.pop(0)
    return True


def card_cost(card_name: str) -> float:
    """Return integer/float elixir cost for card_name."""
    return float(get_card(card_name)["elixir"])
