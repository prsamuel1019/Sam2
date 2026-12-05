"""Typed Gymnasium observation space constructor."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import numpy as np
from gymnasium import spaces

from src.spec import ARENA_H, ARENA_W, GRID_CHANNELS, NUM_CARD_ACTIONS, NUM_TILES, SCALAR_DIM

if TYPE_CHECKING:
    from src.env.sim.types import Observation


def build_observation_space() -> spaces.Space[Observation]:
    """Build the canonical Clash Royale observation space with a typed wrapper."""
    # cast: spaces.Dict lacks the Observation type parameter in Gymnasium stubs.
    return cast(
        "spaces.Space[Observation]",
        spaces.Dict(
            {
                "grid": spaces.Box(low=-1.0, high=5.0, shape=(GRID_CHANNELS, ARENA_H, ARENA_W), dtype=np.float32),
                "scalars": spaces.Box(low=-2.0, high=2.0, shape=(SCALAR_DIM,), dtype=np.float32),
                "card_mask": spaces.MultiBinary(NUM_CARD_ACTIONS),
                "tile_mask": spaces.MultiBinary((NUM_CARD_ACTIONS, NUM_TILES)),
            }
        ),
    )
