"""Pending spell countdown and AoE impact resolution."""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.env.sim.combat import apply_damage_to_entity, apply_damage_to_tower
from src.env.sim.constants import TOWER_SPELL_PAD
from src.env.sim.targeting import dist

if TYPE_CHECKING:
    from src.env.sim.entities import PendingSpell, SimEntity, SimTower


def _hit_entities(sp: PendingSpell, entities: list[SimEntity]) -> int:
    """Apply spell damage and stun to enemy units within radius."""
    hits = 0
    for ent in entities:
        if ent.team == sp.team or ent.hp <= 0:
            continue
        if sp.targets == "ground" and ent.is_flying:
            continue
        if dist(sp.x, sp.y, ent.x, ent.y) <= sp.radius:
            apply_damage_to_entity(ent, sp.damage)
            if sp.stun_duration > 0:
                ent.stun_timer = max(ent.stun_timer, sp.stun_duration)
            hits += 1
    return hits


def _hit_towers(sp: PendingSpell, towers: list[SimTower]) -> int:
    """Apply spell tower damage to standing enemy towers in radius."""
    hits = 0
    for tw in towers:
        if tw.team != sp.team and tw.hp > 0 and dist(sp.x, sp.y, tw.x, tw.y) <= sp.radius + TOWER_SPELL_PAD:
            apply_damage_to_tower(tw, sp.tower_damage, towers)
            hits += 1
    return hits


def _detonate_spell(
    sp: PendingSpell,
    entities: list[SimEntity],
    towers: list[SimTower],
) -> int:
    """Apply spell damage and stun to entities and towers in radius."""
    return _hit_entities(sp, entities) + _hit_towers(sp, towers)


def resolve_pending_spells(
    pending_spells: list[PendingSpell],
    entities: list[SimEntity],
    towers: list[SimTower],
    dt: float,
) -> tuple[list[PendingSpell], float]:
    """Advance spell timers, detonate expired spells, and return remaining + player hits."""
    p_spell_hits = 0.0
    remaining: list[PendingSpell] = []
    for sp in pending_spells:
        sp.timer -= dt
        if sp.timer <= 0:
            hits = _detonate_spell(sp, entities, towers)
            if sp.team == 0:
                p_spell_hits += float(hits)
        else:
            remaining.append(sp)
    return remaining, p_spell_hits
