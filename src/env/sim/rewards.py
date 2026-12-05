"""Reward shaping and match termination resolution."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from src.env.sim.constants import (
    DEFAULT_REWARD_CFG,
    DEFENSE_FAR_DIST,
    DEFENSE_NEAR_DIST,
    MATCH_DURATION,
    OPP_HALF_Y,
    OVERTIME_DURATION,
    RewardConfig,
)
from src.env.sim.targeting import dist

if TYPE_CHECKING:
    from src.env.sim.entities import SimEntity, SimTower


@dataclass(frozen=True)
class StepDelta:
    """Pre/post step HP, crown, and action telemetry used to shape reward."""

    p_hp_before: float
    e_hp_before: float
    p_hp_after: float
    e_hp_after: float
    p_crowns_before: int
    e_crowns_before: int
    p_crowns_after: int
    e_crowns_after: int
    enemy_ent_hp_before: float
    enemy_ent_hp_after: float
    player_ent_hp_before: float
    player_ent_hp_after: float
    played_spell: bool
    total_spell_hits: float
    invalid_penalty: float
    elixir_leak_penalty: float
    defensive_bonus: float


def compute_step_reward(delta: StepDelta, cfg: RewardConfig = DEFAULT_REWARD_CFG) -> float:
    """Compute shaped step reward from tower HP, crowns, troop trades, and spell usage."""
    reward = 0.0
    reward += ((delta.e_hp_before - delta.e_hp_after) / cfg.tower_hp_scale) * cfg.tower_hp_weight
    reward -= ((delta.p_hp_before - delta.p_hp_after) / cfg.tower_hp_scale) * cfg.tower_hp_weight
    reward += (delta.p_crowns_after - delta.p_crowns_before) * cfg.crown_weight
    reward -= (delta.e_crowns_after - delta.e_crowns_before) * cfg.crown_weight

    enemy_trade = (delta.enemy_ent_hp_before - delta.enemy_ent_hp_after) / cfg.unit_hp_scale
    player_trade = (delta.player_ent_hp_before - delta.player_ent_hp_after) / cfg.unit_hp_scale
    reward += float(np.clip(enemy_trade, cfg.unit_clip_min, cfg.unit_clip_max)) * cfg.enemy_trade_weight
    reward -= float(np.clip(player_trade, cfg.unit_clip_min, cfg.unit_clip_max)) * cfg.player_trade_weight

    if delta.played_spell and delta.total_spell_hits == 0:
        reward += cfg.wasted_spell_penalty
    elif delta.played_spell and delta.total_spell_hits >= cfg.multi_hit_min:
        reward += cfg.multi_hit_spell_bonus

    reward += delta.invalid_penalty + delta.elixir_leak_penalty + delta.defensive_bonus
    return float(reward)


def _king_alive(towers: list[SimTower], team: int) -> bool:
    """Return True if the specified team's King Tower has positive HP."""
    return any(tower.team == team and tower.kind == "king" and tower.hp > 0 for tower in towers)


def _crown_winner_bonus(p_crowns: int, e_crowns: int, bonus_mag: float) -> tuple[int, float]:
    """Return (winner, signed_bonus) from unequal crown counts."""
    winner = 0 if p_crowns > e_crowns else 1
    return winner, bonus_mag if winner == 0 else -bonus_mag


def _check_timeout(
    match_time: float,
    in_overtime: bool,
    crowns: tuple[int, int],
    tower_hps: tuple[float, float],
    cfg: RewardConfig,
) -> tuple[bool, bool, int, float, bool]:
    """Evaluate regulation/overtime clock termination and tiebreakers."""
    p_crowns, e_crowns = crowns
    p_hp, e_hp = tower_hps
    if (in_overtime or match_time >= MATCH_DURATION) and p_crowns != e_crowns:
        winner, bonus = _crown_winner_bonus(p_crowns, e_crowns, cfg.regulation_win_bonus)
        return True, False, winner, bonus, in_overtime
    if match_time >= MATCH_DURATION and not in_overtime:
        return False, False, -2, 0.0, True
    if match_time >= MATCH_DURATION + OVERTIME_DURATION:
        winner = _tiebreak_winner(p_crowns, e_crowns, p_hp, e_hp)
        bonus = cfg.tiebreaker_win_bonus if winner == 0 else (-cfg.tiebreaker_win_bonus if winner == 1 else 0.0)
        return False, True, winner, bonus, in_overtime
    return False, False, -2, 0.0, in_overtime


def check_termination(
    towers: list[SimTower],
    clock: tuple[float, bool],
    crowns: tuple[int, int],
    tower_hps: tuple[float, float],
    cfg: RewardConfig = DEFAULT_REWARD_CFG,
) -> tuple[bool, bool, int, float, bool]:
    """Evaluate win/draw/overtime state; returns (term, trunc, winner, bonus, next_overtime)."""
    match_time, in_overtime = clock
    if not _king_alive(towers, 1):
        return True, False, 0, cfg.king_win_bonus, in_overtime
    if not _king_alive(towers, 0):
        return True, False, 1, -cfg.king_win_bonus, in_overtime
    return _check_timeout(match_time, in_overtime, crowns, tower_hps, cfg)


def _tiebreak_winner(p_crowns: int, e_crowns: int, p_hp: float, e_hp: float) -> int:
    """Resolve winner at overtime timeout using crowns then remaining tower HP."""
    if p_crowns != e_crowns:
        return 0 if p_crowns > e_crowns else 1
    if e_hp != p_hp:
        return 0 if p_hp > e_hp else 1
    return -1


def defense_proximity_bonus(
    entities: list[SimEntity],
    dx_pos: float,
    dy_pos: float,
    cfg: RewardConfig = DEFAULT_REWARD_CFG,
) -> float:
    """Score proximity of a defensive troop placement to enemy threats on player's half."""
    nearest: float | None = None
    for ent in entities:
        if ent.team == 1 and ent.hp > 0 and ent.y >= OPP_HALF_Y:
            d = dist(dx_pos, dy_pos, ent.x, ent.y)
            if nearest is None or d < nearest:
                nearest = d
    if nearest is None:
        return 0.0
    if nearest <= DEFENSE_NEAR_DIST:
        return cfg.defense_near_bonus
    if nearest > DEFENSE_FAR_DIST:
        return cfg.defense_far_penalty
    return 0.0
