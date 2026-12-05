"""Damage application, splash resolution, and tower totals."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from src.env.sim import targeting
from src.env.sim.constants import MELEE_PAD, TOWER_MELEE_PAD, TOWER_SCAN_PAD
from src.env.sim.targeting import can_target, dist

if TYPE_CHECKING:
    from src.env.sim.entities import SimEntity, SimTower


def _team_hp(towers: list[SimTower], team: int) -> float:
    """Return total remaining tower HP for one team."""
    total = 0.0
    for tower in towers:
        if tower.team == team:
            total += tower.hp
    return total


def _team_crowns(towers: list[SimTower], team: int) -> int:
    """Return destroyed-tower crown count earned by team."""
    crowns = 0
    enemy_team = 1 - team
    for tower in towers:
        if tower.team == enemy_team and tower.hp <= 0:
            crowns += 1
    return crowns


def tower_totals(towers: list[SimTower]) -> tuple[float, float, int, int]:
    """Return (player_hp, enemy_hp, player_crowns, enemy_crowns)."""
    return (
        _team_hp(towers, 0),
        _team_hp(towers, 1),
        _team_crowns(towers, 0),
        _team_crowns(towers, 1),
    )


def apply_damage_to_entity(target: SimEntity, dmg: float) -> None:
    """Subtract damage from a unit or building entity."""
    target.hp -= dmg


def apply_damage_to_tower(tower: SimTower, dmg: float, towers: list[SimTower]) -> None:
    """Apply tower damage and wake the King Tower on hit or princess destruction."""
    tower.hp = max(0.0, tower.hp - dmg)
    if tower.kind == "king" and tower.hp > 0:
        tower.active = True
    elif tower.hp <= 0:
        for t in towers:
            if t.team == tower.team and t.kind == "king":
                t.active = True


def strike_entity(attacker: SimEntity, target: SimEntity, entities: list[SimEntity]) -> None:
    """Deal single-target or splash damage from attacker to target entity."""
    if attacker.splash_radius > 0:
        for other in entities:
            if other.team == attacker.team or other.hp <= 0:
                continue
            if not can_target(attacker.targets, other.is_flying, other.is_building):
                continue
            if dist(target.x, target.y, other.x, other.y) <= attacker.splash_radius:
                apply_damage_to_entity(other, attacker.damage)
    else:
        apply_damage_to_entity(target, attacker.damage)
    attacker.attack_cd = attacker.hit_speed
    if attacker.is_kamikaze:
        attacker.hp = 0.0


def strike_tower(attacker: SimEntity, tower: SimTower, towers: list[SimTower]) -> None:
    """Deal entity damage to an enemy tower and reset attack cooldown."""
    apply_damage_to_tower(tower, attacker.damage, towers)
    attacker.attack_cd = attacker.hit_speed
    if attacker.is_kamikaze:
        attacker.hp = 0.0


def update_towers(towers: list[SimTower], entities: list[SimEntity], dt: float) -> None:
    """Advance tower cooldowns and fire at the closest in-range enemy unit."""
    for tw in towers:
        if tw.hp <= 0 or not tw.active:
            continue
        tw.attack_cd = max(0.0, tw.attack_cd - dt)
        if tw.attack_cd > 0:
            continue
        best: SimEntity | None = None
        best_d = tw.range + TOWER_SCAN_PAD
        for ent in entities:
            if ent.team != tw.team and ent.hp > 0:
                d = dist(tw.x, tw.y, ent.x, ent.y)
                if d <= best_d:
                    best_d = d
                    best = ent
        if best is not None:
            apply_damage_to_entity(best, tw.damage)
            tw.attack_cd = tw.hit_speed


def in_melee_or_ranged_reach(attacker: SimEntity, target: SimEntity) -> bool:
    """Return True if target entity is within attacker's effective attack range."""
    return dist(attacker.x, attacker.y, target.x, target.y) <= attacker.range + MELEE_PAD


def in_tower_reach(attacker: SimEntity, tower: SimTower) -> bool:
    """Return True if target tower is within attacker's attack range."""
    return dist(attacker.x, attacker.y, tower.x, tower.y) <= attacker.range + TOWER_MELEE_PAD


def team_entity_hp(entities: list[SimEntity], team: int) -> float:
    """Return total remaining HP across living units and buildings for team."""
    return sum(ent.hp for ent in entities if ent.team == team)


def _engage_entity(ent: SimEntity, target: SimEntity, entities: list[SimEntity], dt: float) -> None:
    """Attack locked entity if in reach, otherwise move toward it."""
    if in_melee_or_ranged_reach(ent, target):
        if ent.attack_cd <= 0:
            strike_entity(ent, target, entities)
    elif not ent.is_building and ent.speed > 0:
        targeting.move_toward(ent, target.x, target.y, dt)


def _engage_tower(ent: SimEntity, tower: SimTower, towers: list[SimTower], dt: float) -> None:
    """Attack locked enemy tower if in reach, otherwise march toward it."""
    if in_tower_reach(ent, tower):
        ent.locked_tower = tower.kind
        if ent.attack_cd <= 0:
            strike_tower(ent, tower, towers)
    else:
        targeting.move_toward(ent, tower.x, tower.y, dt)


@dataclass(frozen=True)
class EntityContext:
    """Shared arena entity and tower lookup context for one physics tick."""

    entities: list[SimEntity]
    towers: list[SimTower]
    entity_by_uid: dict[int, SimEntity]
    tower_by_key: dict[tuple[int, str], SimTower]


def _act_on_target(ent: SimEntity, dt: float, ctx: EntityContext) -> None:
    """Acquire/validate target lock and either attack or move."""
    locked_ent = targeting.validate_entity_lock(ent, ctx.entity_by_uid)
    locked_tw = targeting.validate_tower_lock(ent, ctx.tower_by_key)
    if locked_ent is None and locked_tw is None:
        locked_ent = targeting.scan_sight_for_entity(ent, ctx.entities)
    if locked_ent is not None:
        _engage_entity(ent, locked_ent, ctx.entities, dt)
    elif not ent.is_building:
        best_tw = locked_tw or targeting.find_nearest_tower(ent, ctx.towers)
        if best_tw is not None:
            _engage_tower(ent, best_tw, ctx.towers, dt)


def step_entity_ai(ent: SimEntity, dt: float, ctx: EntityContext) -> None:
    """Run one physics tick for a living entity (deploy, decay, stun, lock, move/attack)."""
    if ent.hp <= 0:
        return
    if ent.deploy_timer > 0:
        ent.deploy_timer = max(0.0, ent.deploy_timer - dt)
        return
    if ent.is_building and ent.lifetime > 0:
        ent.hp -= (ent.max_hp / ent.lifetime) * dt
        if ent.hp <= 0:
            return
    if ent.stun_timer > 0:
        ent.stun_timer = max(0.0, ent.stun_timer - dt)
        ent.locked_uid = None
        ent.locked_tower = None
        return
    ent.attack_cd = max(0.0, ent.attack_cd - dt)
    _act_on_target(ent, dt, ctx)
