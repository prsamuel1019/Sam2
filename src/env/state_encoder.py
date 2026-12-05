"""Canonical 18x32 arena grid + scalar encoder shared by simulator and live vision."""

from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from src.env.cards import card_feature_vector, get_card
from src.spec import (
    ARENA_H,
    ARENA_W,
    CARD_FEATURE_DIM,
    GRID_CHANNELS,
    HAND_SIZE,
    NUM_TILES,
    SCALAR_DIM,
    WAIT_ACTION,
)

if TYPE_CHECKING:
    from collections.abc import Iterable

RIVER_Y: tuple[int, int] = (15, 16)
LEFT_BRIDGE_X: tuple[int, int] = (3, 4)
RIGHT_BRIDGE_X: tuple[int, int] = (13, 14)

PRINCESS_MAX_HP: float = 3052.0
KING_MAX_HP: float = 4824.0
UNIT_HP_NORM: float = 3000.0
TIME_NORM_SEC: float = 180.0
ELIXIR_NORM_MAX: float = 10.0
ELIXIR_EPS: float = 1e-6
THREAT_BASE_Y: float = 10.0
THREAT_SPAN_Y: float = 21.0
THREAT_BASE_WEIGHT: float = 0.25
PRESSURE_BASE_WEIGHT: float = 0.5
PRESSURE_TANH_SCALE: float = 0.5
TERRAIN_CH: int = 9
VALID_TROOP_CH: int = 10
THREAT_PROX_CH: int = 11


@dataclass
class UnitSnapshot:
    """Normalized unit snapshot shared by simulator and live vision."""

    team: int
    x: float
    y: float
    hp: float
    max_hp: float
    is_flying: bool = False
    is_ranged_or_splash: bool = False
    targets_buildings: bool = False
    is_building: bool = False


@dataclass
class TowerSnapshot:
    """Normalized tower snapshot shared by simulator and live vision."""

    team: int
    kind: str
    x: float
    y: float
    hp: float
    max_hp: float


@dataclass(frozen=True)
class ObservationInput:
    """Parameter bundle passed to encode_observation."""

    units: Iterable[UnitSnapshot]
    towers: Iterable[TowerSnapshot]
    player_elixir: float
    time_remaining: float
    hand_cards: list[str]
    is_double_elixir: bool = False
    is_overtime: bool = False


def build_terrain_channel() -> np.ndarray:
    """Channel 9: 1.0 on bridges, -1.0 on impassable river, 0.0 elsewhere."""
    terrain = np.zeros((ARENA_H, ARENA_W), dtype=np.float32)
    for ry in RIVER_Y:
        terrain[ry, :] = -1.0
        for bx in LEFT_BRIDGE_X + RIGHT_BRIDGE_X:
            terrain[ry, bx] = 1.0
    return terrain


@functools.cache
def _cached_terrain_channel() -> np.ndarray:
    """Return cached static terrain channel without allocating on module import."""
    return build_terrain_channel()


def build_valid_troop_mask(enemy_left_alive: bool, enemy_right_alive: bool) -> np.ndarray:
    """Return (32, 18) boolean mask of legal troop/building deploy tiles for bottom player."""
    mask = np.zeros((ARENA_H, ARENA_W), dtype=bool)
    mask[17:32, :] = True
    if not enemy_left_alive:
        mask[10:15, 0:9] = True
    if not enemy_right_alive:
        mask[10:15, 9:18] = True
    for tx, ty in [(3, 25), (14, 25)]:
        mask[ty - 1 : ty + 2, tx - 1 : tx + 2] = False
    mask[28:32, 7:11] = False
    return mask


def _encode_towers_grid(
    grid: np.ndarray,
    towers: Iterable[TowerSnapshot],
) -> tuple[dict[tuple[int, str], float], bool, bool]:
    """Paint tower footprints onto channels 7-8 and collect HP ratios."""
    tower_hp_map: dict[tuple[int, str], float] = {}
    enemy_left_alive, enemy_right_alive = True, True
    for t in towers:
        ratio = max(0.0, t.hp / max(t.max_hp, 1.0))
        tower_hp_map[(t.team, t.kind)] = ratio
        if t.team == 1 and t.kind == "left":
            enemy_left_alive = t.hp > 0
        elif t.team == 1 and t.kind == "right":
            enemy_right_alive = t.hp > 0
        if t.hp > 0:
            ix = int(np.clip(round(t.x), 0, ARENA_W - 1))
            iy = int(np.clip(round(t.y), 0, ARENA_H - 1))
            ch = 7 if t.team == 0 else 8
            grid[ch, max(0, iy - 1) : min(ARENA_H, iy + 2), max(0, ix - 1) : min(ARENA_W, ix + 2)] = ratio
    return tower_hp_map, enemy_left_alive, enemy_right_alive


def _encode_unit_entry(grid: np.ndarray, u: UnitSnapshot) -> tuple[float, float]:
    """Encode a single living unit onto grid channels and return (left_p, right_p)."""
    ix = int(np.clip(round(u.x), 0, ARENA_W - 1))
    iy = int(np.clip(round(u.y), 0, ARENA_H - 1))
    hp_norm = min(u.hp / UNIT_HP_NORM, 2.0)
    if u.team == 0:
        grid[0, iy, ix] = min(grid[0, iy, ix] + hp_norm, 3.0)
        ch = 2 if (u.is_ranged_or_splash or u.is_flying) else 1
        grid[ch, iy, ix] = min(grid[ch, iy, ix] + 1.0, 5.0)
        return 0.0, 0.0

    grid[3, iy, ix] = min(grid[3, iy, ix] + hp_norm, 3.0)
    ch = 5 if (u.is_ranged_or_splash or u.is_flying) else 4
    grid[ch, iy, ix] = min(grid[ch, iy, ix] + 1.0, 5.0)
    if u.targets_buildings:
        grid[6, iy, ix] = min(grid[6, iy, ix] + 1.0, 3.0)
    proximity = max(0.0, (iy - THREAT_BASE_Y) / THREAT_SPAN_Y)
    grid[THREAT_PROX_CH, iy, ix] = min(grid[THREAT_PROX_CH, iy, ix] + hp_norm * (THREAT_BASE_WEIGHT + proximity), 3.0)
    pressure = hp_norm * (PRESSURE_BASE_WEIGHT + proximity)
    return (pressure, 0.0) if ix < ARENA_W / 2 else (0.0, pressure)


def _encode_units_grid(grid: np.ndarray, units: Iterable[UnitSnapshot]) -> tuple[float, float]:
    """Encode all living units onto channels 0-6 and 11, returning lane pressures."""
    left_p, right_p = 0.0, 0.0
    for u in units:
        if u.hp <= 0:
            continue
        dl, dr = _encode_unit_entry(grid, u)
        left_p += dl
        right_p += dr
    return left_p, right_p


def _encode_scalars_prefix(
    obs_in: ObservationInput,
    tower_hp_map: dict[tuple[int, str], float],
) -> np.ndarray:
    """Encode elixir, timer, overtime flags, and 6 tower HP ratios into scalar vector."""
    scalars = np.zeros((SCALAR_DIM,), dtype=np.float32)
    scalars[0] = np.clip(obs_in.player_elixir / ELIXIR_NORM_MAX, 0.0, 1.0)
    scalars[1] = np.clip(obs_in.time_remaining / TIME_NORM_SEC, 0.0, 1.0)
    scalars[2] = 1.0 if obs_in.is_double_elixir else 0.0
    scalars[3] = 1.0 if obs_in.is_overtime else 0.0
    keys = [(0, "left"), (0, "right"), (0, "king"), (1, "left"), (1, "right"), (1, "king")]
    for idx, key in enumerate(keys, start=4):
        scalars[idx] = tower_hp_map.get(key, 0.0)
    return scalars


def _encode_hand_and_masks(
    scalars: np.ndarray,
    obs_in: ObservationInput,
    valid_troop_2d: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Populate hand card features, card_mask, and per-slot tile_mask."""
    card_mask = np.zeros((5,), dtype=bool)
    card_mask[WAIT_ACTION] = True
    tile_mask = np.zeros((5, NUM_TILES), dtype=bool)
    tile_mask[WAIT_ACTION, :] = True
    valid_flat = valid_troop_2d.reshape(-1)
    any_playable = False
    offset = 10
    for idx in range(HAND_SIZE):
        if idx < len(obs_in.hand_cards) and obs_in.hand_cards[idx]:
            cname = obs_in.hand_cards[idx]
            card = get_card(cname)
            scalars[offset : offset + CARD_FEATURE_DIM] = card_feature_vector(cname)
            can_afford = obs_in.player_elixir + ELIXIR_EPS >= float(card["elixir"])
            card_mask[idx] = can_afford
            any_playable = any_playable or can_afford
            anywhere = card["card_type"] == "spell" or bool(card.get("anywhere_deploy", False))
            tile_mask[idx, :] = True if anywhere else valid_flat
        offset += CARD_FEATURE_DIM
    return card_mask, tile_mask, any_playable


def encode_observation(obs_in: ObservationInput) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Encode game state into canonical (grid, scalars, card_mask, tile_mask) tensors."""
    grid = np.zeros((GRID_CHANNELS, ARENA_H, ARENA_W), dtype=np.float32)
    grid[TERRAIN_CH] = _cached_terrain_channel()
    tower_hp_map, e_left_alive, e_right_alive = _encode_towers_grid(grid, obs_in.towers)
    valid_troop_2d = build_valid_troop_mask(e_left_alive, e_right_alive)
    grid[VALID_TROOP_CH] = valid_troop_2d.astype(np.float32)
    left_p, right_p = _encode_units_grid(grid, obs_in.units)

    scalars = _encode_scalars_prefix(obs_in, tower_hp_map)
    card_mask, tile_mask, any_playable = _encode_hand_and_masks(scalars, obs_in, valid_troop_2d)
    scalars[10 + HAND_SIZE * CARD_FEATURE_DIM] = 1.0 if any_playable else 0.0
    scalars[10 + HAND_SIZE * CARD_FEATURE_DIM + 1] = np.tanh((left_p - right_p) * PRESSURE_TANH_SCALE)
    return grid, scalars, card_mask, tile_mask
