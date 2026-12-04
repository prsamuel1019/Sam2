"""Canonical 18x32 arena grid + scalar encoder shared by simulator and live vision."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from src.env.cards import CARD_FEATURE_DIM, card_feature_vector, get_card

ARENA_W = 18
ARENA_H = 32
NUM_TILES = ARENA_W * ARENA_H  # 576
GRID_CHANNELS = 12
SCALAR_DIM = 10 + 4 * CARD_FEATURE_DIM + 2  # 52

RIVER_Y = (15, 16)
LEFT_BRIDGE_X = (3, 4)
RIGHT_BRIDGE_X = (13, 14)

PRINCESS_MAX_HP = 3052.0
KING_MAX_HP = 4824.0


@dataclass
class UnitSnapshot:
    team: int  # 0 = player (bottom), 1 = enemy (top)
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
    team: int
    kind: str  # "left", "right", "king"
    x: float
    y: float
    hp: float
    max_hp: float


def build_terrain_channel() -> np.ndarray:
    """Channel 9: 1.0 on bridges, -1.0 on impassable river, 0.0 elsewhere."""
    terrain = np.zeros((ARENA_H, ARENA_W), dtype=np.float32)
    for ry in RIVER_Y:
        terrain[ry, :] = -1.0
        for bx in LEFT_BRIDGE_X + RIGHT_BRIDGE_X:
            terrain[ry, bx] = 1.0
    return terrain


TERRAIN_CHANNEL = build_terrain_channel()


def build_valid_troop_mask(enemy_left_alive: bool, enemy_right_alive: bool) -> np.ndarray:
    """Return (32, 18) boolean mask of legal troop/building deploy tiles for bottom player."""
    mask = np.zeros((ARENA_H, ARENA_W), dtype=bool)
    # Standard friendly half (below river)
    mask[17:32, :] = True
    # Pocket unlocks when an enemy princess tower is destroyed
    if not enemy_left_alive:
        mask[10:15, 0:9] = True
    if not enemy_right_alive:
        mask[10:15, 9:18] = True

    # Exclude friendly tower footprints so units aren't dropped inside tower collision boxes
    for tx, ty in [(3, 25), (14, 25)]:
        mask[ty - 1 : ty + 2, tx - 1 : tx + 2] = False
    mask[28:32, 7:11] = False
    return mask


def encode_observation(
    units: Iterable[UnitSnapshot],
    towers: Iterable[TowerSnapshot],
    player_elixir: float,
    time_remaining: float,
    hand_cards: list[str],
    is_double_elixir: bool,
    is_overtime: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Encode game state into canonical tensors used identically by simulator and live vision.

    Returns:
        grid: (12, 32, 18) float32
        scalars: (52,) float32
        card_mask: (5,) bool  (0..3 = card slots, 4 = WAIT)
        tile_mask: (5, 576) bool
    """
    grid = np.zeros((GRID_CHANNELS, ARENA_H, ARENA_W), dtype=np.float32)
    grid[9] = TERRAIN_CHANNEL

    tower_hp_map: dict[tuple[int, str], float] = {}
    enemy_left_alive = True
    enemy_right_alive = True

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

    valid_troop_2d = build_valid_troop_mask(enemy_left_alive, enemy_right_alive)
    grid[10] = valid_troop_2d.astype(np.float32)

    left_pressure = 0.0
    right_pressure = 0.0

    for u in units:
        if u.hp <= 0:
            continue
        ix = int(np.clip(round(u.x), 0, ARENA_W - 1))
        iy = int(np.clip(round(u.y), 0, ARENA_H - 1))
        hp_norm = min(u.hp / 3000.0, 2.0)

        if u.team == 0:
            grid[0, iy, ix] = min(grid[0, iy, ix] + hp_norm, 3.0)
            if u.is_ranged_or_splash or u.is_flying:
                grid[2, iy, ix] = min(grid[2, iy, ix] + 1.0, 5.0)
            else:
                grid[1, iy, ix] = min(grid[1, iy, ix] + 1.0, 5.0)
        else:
            grid[3, iy, ix] = min(grid[3, iy, ix] + hp_norm, 3.0)
            if u.is_ranged_or_splash or u.is_flying:
                grid[5, iy, ix] = min(grid[5, iy, ix] + 1.0, 5.0)
            else:
                grid[4, iy, ix] = min(grid[4, iy, ix] + 1.0, 5.0)
            if u.targets_buildings:
                grid[6, iy, ix] = min(grid[6, iy, ix] + 1.0, 3.0)

            # Threat proximity near friendly half
            proximity = max(0.0, (iy - 10) / 21.0)
            grid[11, iy, ix] = min(grid[11, iy, ix] + hp_norm * (0.25 + proximity), 3.0)
            if ix < ARENA_W / 2:
                left_pressure += hp_norm * (0.5 + proximity)
            else:
                right_pressure += hp_norm * (0.5 + proximity)

    scalars = np.zeros((SCALAR_DIM,), dtype=np.float32)
    scalars[0] = np.clip(player_elixir / 10.0, 0.0, 1.0)
    scalars[1] = np.clip(time_remaining / 180.0, 0.0, 1.0)
    scalars[2] = 1.0 if is_double_elixir else 0.0
    scalars[3] = 1.0 if is_overtime else 0.0
    scalars[4] = tower_hp_map.get((0, "left"), 0.0)
    scalars[5] = tower_hp_map.get((0, "right"), 0.0)
    scalars[6] = tower_hp_map.get((0, "king"), 0.0)
    scalars[7] = tower_hp_map.get((1, "left"), 0.0)
    scalars[8] = tower_hp_map.get((1, "right"), 0.0)
    scalars[9] = tower_hp_map.get((1, "king"), 0.0)

    card_mask = np.zeros((5,), dtype=bool)
    card_mask[4] = True  # WAIT is always valid
    tile_mask = np.zeros((5, NUM_TILES), dtype=bool)
    tile_mask[4, :] = True  # dummy tile mask for WAIT

    valid_troop_flat = valid_troop_2d.reshape(-1)
    any_playable = False

    offset = 10
    for idx in range(4):
        if idx < len(hand_cards) and hand_cards[idx]:
            cname = hand_cards[idx]
            card = get_card(cname)
            scalars[offset : offset + CARD_FEATURE_DIM] = card_feature_vector(cname)
            can_afford = player_elixir + 1e-6 >= card["elixir"]
            card_mask[idx] = can_afford
            if can_afford:
                any_playable = True
            if card["card_type"] == "spell" or card.get("anywhere_deploy", False):
                tile_mask[idx, :] = True
            else:
                tile_mask[idx, :] = valid_troop_flat
        offset += CARD_FEATURE_DIM

    scalars[offset] = 1.0 if any_playable else 0.0
    scalars[offset + 1] = np.tanh((left_pressure - right_pressure) * 0.5)

    return grid, scalars, card_mask, tile_mask
