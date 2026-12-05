"""Mutable entity, tower, and pending-spell state structures."""

from __future__ import annotations

from dataclasses import dataclass

from src.env.sim.constants import (
    ENEMY_KING_Y,
    ENEMY_PRINCESS_Y,
    KING_DAMAGE,
    KING_HIT_SPEED,
    KING_RANGE,
    LEFT_LANE_X,
    PLAYER_KING_Y,
    PLAYER_PRINCESS_Y,
    PRINCESS_DAMAGE,
    PRINCESS_HIT_SPEED,
    PRINCESS_RANGE,
    RIGHT_LANE_X,
)
from src.env.state_encoder import KING_MAX_HP, PRINCESS_MAX_HP


@dataclass
class SimEntity:
    """Live troop or building entity on the 18x32 arena."""

    uid: int
    team: int
    name: str
    x: float
    y: float
    hp: float
    max_hp: float
    damage: float
    hit_speed: float
    speed: float
    range: float
    is_flying: bool
    targets: str
    splash_radius: float
    stun_duration: float
    is_building: bool
    lifetime: float
    is_kamikaze: bool
    sight_range: float = 5.5
    deploy_timer: float = 1.0
    attack_cd: float = 0.2
    stun_timer: float = 0.0
    locked_uid: int | None = None
    locked_tower: str | None = None


@dataclass
class SimTower:
    """Princess or King tower structure."""

    team: int
    kind: str
    x: float
    y: float
    hp: float
    max_hp: float
    damage: float = PRINCESS_DAMAGE
    hit_speed: float = PRINCESS_HIT_SPEED
    range: float = PRINCESS_RANGE
    active: bool = True
    attack_cd: float = 0.0


@dataclass
class PendingSpell:
    """In-flight spell awaiting impact timer."""

    team: int
    name: str
    x: float
    y: float
    damage: float
    tower_damage: float
    radius: float
    targets: str
    stun_duration: float
    timer: float


def build_initial_towers() -> list[SimTower]:
    """Create the six Tournament Standard towers for both teams."""
    return [
        SimTower(0, "left", LEFT_LANE_X, PLAYER_PRINCESS_Y, PRINCESS_MAX_HP, PRINCESS_MAX_HP),
        SimTower(0, "right", RIGHT_LANE_X, PLAYER_PRINCESS_Y, PRINCESS_MAX_HP, PRINCESS_MAX_HP),
        SimTower(
            0,
            "king",
            9.0,
            PLAYER_KING_Y,
            KING_MAX_HP,
            KING_MAX_HP,
            damage=KING_DAMAGE,
            hit_speed=KING_HIT_SPEED,
            range=KING_RANGE,
            active=False,
        ),
        SimTower(1, "left", LEFT_LANE_X, ENEMY_PRINCESS_Y, PRINCESS_MAX_HP, PRINCESS_MAX_HP),
        SimTower(1, "right", RIGHT_LANE_X, ENEMY_PRINCESS_Y, PRINCESS_MAX_HP, PRINCESS_MAX_HP),
        SimTower(
            1,
            "king",
            9.0,
            ENEMY_KING_Y,
            KING_MAX_HP,
            KING_MAX_HP,
            damage=KING_DAMAGE,
            hit_speed=KING_HIT_SPEED,
            range=KING_RANGE,
            active=False,
        ),
    ]
