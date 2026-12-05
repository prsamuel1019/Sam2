"""Target acquisition, lock validation, and bridge-aware pathing."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from src.env.sim.constants import (
    ARENA_MAX_X,
    ARENA_MAX_Y,
    ARENA_MIN_COORD,
    BRIDGE_ALIGN_TOL,
    BRIDGE_Y,
    BUILDING_CHASE_PAD,
    LEFT_LANE_X,
    MAX_SCAN_DIST,
    MOVE_EPS,
    RIGHT_LANE_X,
    RIVER_CLEAR_TOP_Y,
    RIVER_NORTH_Y,
    RIVER_SOUTH_Y,
    TROOP_CHASE_PAD,
)

if TYPE_CHECKING:
    from src.env.sim.entities import SimEntity, SimTower


def can_target(attacker_targets: str, target_is_flying: bool, target_is_building: bool) -> bool:
    """Return True if attacker targeting rule permits hitting the target."""
    if attacker_targets == "buildings":
        return target_is_building
    if attacker_targets == "ground":
        return not target_is_flying
    return True


def dist(x1: float, y1: float, x2: float, y2: float) -> float:
    """Compute Euclidean distance between two arena points."""
    return math.hypot(x2 - x1, y2 - y1)


def _bridge_waypoint(ent: SimEntity, tx: float, ty: float) -> tuple[float, float]:
    """Route ground troops through the nearest bridge when target is across the river."""
    if ent.is_flying or ent.speed <= 0:
        return tx, ty
    crosses = (ent.y > RIVER_SOUTH_Y and ty < RIVER_CLEAR_TOP_Y) or (ent.y < RIVER_NORTH_Y and ty > RIVER_SOUTH_Y)
    if not crosses:
        return tx, ty
    bridge_x = LEFT_LANE_X if abs(ent.x - LEFT_LANE_X) <= abs(ent.x - RIGHT_LANE_X) else RIGHT_LANE_X
    if abs(ent.x - bridge_x) > BRIDGE_ALIGN_TOL:
        return bridge_x, BRIDGE_Y
    return tx, ty


def move_toward(ent: SimEntity, tx: float, ty: float, dt: float) -> None:
    """Advance entity toward (tx, ty), routing ground units across nearest bridge."""
    tx, ty = _bridge_waypoint(ent, tx, ty)
    dx, dy = tx - ent.x, ty - ent.y
    d = math.hypot(dx, dy)
    if d > MOVE_EPS:
        step = min(ent.speed * dt, d)
        ent.x = float(np.clip(ent.x + (dx / d) * step, ARENA_MIN_COORD, ARENA_MAX_X))
        ent.y = float(np.clip(ent.y + (dy / d) * step, ARENA_MIN_COORD, ARENA_MAX_Y))


def validate_entity_lock(
    ent: SimEntity,
    entity_by_uid: dict[int, SimEntity],
) -> SimEntity | None:
    """Return currently locked enemy entity if alive and within chase distance."""
    if ent.locked_uid is None:
        return None
    cand = entity_by_uid.get(ent.locked_uid)
    if cand is not None and cand.hp > 0:
        max_chase = (ent.range + BUILDING_CHASE_PAD) if ent.is_building else (ent.sight_range + TROOP_CHASE_PAD)
        if dist(ent.x, ent.y, cand.x, cand.y) <= max_chase:
            return cand
    ent.locked_uid = None
    return None


def validate_tower_lock(
    ent: SimEntity,
    tower_by_key: dict[tuple[int, str], SimTower],
) -> SimTower | None:
    """Return currently locked enemy tower if still standing."""
    if ent.locked_tower is None:
        return None
    cand = tower_by_key.get((1 - ent.team, ent.locked_tower))
    if cand is not None and cand.hp > 0:
        return cand
    ent.locked_tower = None
    return None


def scan_sight_for_entity(ent: SimEntity, entities: list[SimEntity]) -> SimEntity | None:
    """Find the closest valid enemy unit/building within sight_range."""
    best: SimEntity | None = None
    best_d = ent.sight_range
    for other in entities:
        if other.team == ent.team or other.hp <= 0:
            continue
        if not can_target(ent.targets, other.is_flying, other.is_building):
            continue
        d = dist(ent.x, ent.y, other.x, other.y)
        if d <= best_d:
            best = other
            best_d = d
    if best is not None:
        ent.locked_uid = best.uid
    return best


def find_nearest_tower(ent: SimEntity, towers: list[SimTower]) -> SimTower | None:
    """Find the closest standing enemy tower."""
    best: SimTower | None = None
    best_d = MAX_SCAN_DIST
    for tw in towers:
        if tw.team != ent.team and tw.hp > 0:
            d = dist(ent.x, ent.y, tw.x, tw.y)
            if d < best_d:
                best = tw
                best_d = d
    return best
