"""Typed simulator constants, configs, and protocols (zero bare literals in logic)."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Protocol, TypedDict

import numpy as np
import torch

from src.env.state_encoder import ARENA_H, ARENA_W

SIM_TICK_DT: float = 0.2  # physics sub-step (seconds)
AGENT_STEP_DT: float = 0.4  # decision interval (2.5 Hz)
MATCH_DURATION: float = 180.0
OVERTIME_DURATION: float = 60.0
MAX_ELIXIR: float = 10.0

STARTING_ELIXIR: float = 5.0
ELIXIR_EPSILON: float = 1e-6
SINGLE_ELIXIR_PERIOD: float = 2.8
DOUBLE_ELIXIR_PERIOD: float = 1.4
DOUBLE_ELIXIR_TIME: float = 120.0
ELIXIR_LEAK_THRESHOLD: float = 9.9

ARENA_MIN_COORD: float = 0.5
ARENA_MAX_X: float = ARENA_W - 1.5
ARENA_MAX_Y: float = ARENA_H - 1.5
LEFT_LANE_X: float = 3.5
RIGHT_LANE_X: float = 14.5
KING_X: float = 9.0
BRIDGE_Y: float = 15.5
RIVER_NORTH_Y: float = 14.5
RIVER_SOUTH_Y: float = 16.5
RIVER_CLEAR_TOP_Y: float = 15.0
BRIDGE_ALIGN_TOL: float = 0.9
MOVE_EPS: float = 1e-4
TILE_CENTER_OFFSET: float = 0.5

PRINCESS_DAMAGE: float = 109.0
PRINCESS_HIT_SPEED: float = 0.8
PRINCESS_RANGE: float = 7.5
KING_DAMAGE: float = 109.0
KING_HIT_SPEED: float = 1.0
KING_RANGE: float = 7.0
PLAYER_PRINCESS_Y: float = 25.5
PLAYER_KING_Y: float = 29.0
ENEMY_PRINCESS_Y: float = 6.5
ENEMY_KING_Y: float = 2.5

DEFAULT_DEPLOY_DELAY: float = 1.0
DEFAULT_ATTACK_CD: float = 0.2
MIN_UNIT_HP: float = 1.0
MIN_HIT_SPEED: float = 0.4
MIN_RANGE: float = 0.6
SPELL_TIMER: float = 0.6
MIN_SPELL_RADIUS: float = 1.5
TOWER_SPELL_PAD: float = 1.0
MELEE_PAD: float = 0.35
TOWER_MELEE_PAD: float = 1.1
TOWER_SCAN_PAD: float = 0.5
BUILDING_CHASE_PAD: float = 0.6
TROOP_CHASE_PAD: float = 2.5
MAX_SCAN_DIST: float = 999.0

SWARM_SPREAD_THRESHOLD: int = 5
SMALL_SPREAD: float = 0.55
LARGE_SPREAD: float = 0.9

HOG_SIGHT_RANGE: float = 9.5
GIANT_SIGHT_RANGE: float = 7.5
HEAVY_TANK_SIGHT_RANGE: float = 7.0
BASE_SIGHT_RANGE: float = 5.8
SIGHT_RANGE_PAD: float = 1.5

CURRICULUM_SELF_PLAY_PROB: float = 0.35
CURRICULUM_MODES: tuple[str, ...] = ("random", "bridge_spam", "heavy_push", "balanced")
CURRICULUM_PROBS: tuple[float, ...] = (0.15, 0.25, 0.25, 0.35)
OPP_INIT_CD_MIN: float = 0.8
OPP_INIT_CD_MAX: float = 2.0
OPP_HALF_Y: float = 16.0

RANGED_OR_SPLASH_RANGE: float = 2.0
HAND_SIZE: int = 4
WAIT_ACTION_IDX: int = 4
DEFENSE_NEAR_DIST: float = 6.0
DEFENSE_FAR_DIST: float = 9.5


@dataclass(frozen=True)
class RewardConfig:
    """Typed reward weights matching pre-refactor shaping."""

    tower_hp_scale: float = 1000.0
    tower_hp_weight: float = 1.2
    crown_weight: float = 2.0
    unit_hp_scale: float = 2000.0
    unit_clip_min: float = -0.2
    unit_clip_max: float = 0.25
    enemy_trade_weight: float = 0.25
    player_trade_weight: float = 0.10
    wasted_spell_penalty: float = -0.12
    multi_hit_spell_bonus: float = 0.08
    multi_hit_min: int = 2
    invalid_action_penalty: float = -0.05
    elixir_leak_penalty: float = -0.015
    defense_near_bonus: float = 0.08
    defense_far_penalty: float = -0.08
    king_win_bonus: float = 5.0
    regulation_win_bonus: float = 4.0
    tiebreaker_win_bonus: float = 3.0


DEFAULT_REWARD_CFG = RewardConfig()


class Observation(TypedDict):
    """Canonical gymnasium observation dictionary."""

    grid: np.ndarray
    scalars: np.ndarray
    card_mask: np.ndarray
    tile_mask: np.ndarray


class StepInfo(TypedDict):
    """Per-step diagnostic dictionary returned by ClashRoyaleSimEnv.step."""

    winner: int
    player_crowns: int
    enemy_crowns: int
    player_tower_hp: float
    enemy_tower_hp: float
    opponent_policy: str
    match_time: float


class OpponentModelProtocol(Protocol):
    """Protocol for neural models driving self-play opponents."""

    def parameters(self) -> Iterator[torch.nn.Parameter]:
        """Yield model parameters to inspect target device."""
        ...

    def forward_action_and_value(  # noqa: PLR0913, PLR0917
        self,
        grid: torch.Tensor,
        scalars: torch.Tensor,
        card_mask: torch.Tensor,
        tile_mask: torch.Tensor,
        card_action: torch.Tensor | None = None,
        tile_action: torch.Tensor | None = None,
        deterministic: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Return sampled or argmax card and tile action tensors."""
        ...
