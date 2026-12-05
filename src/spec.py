"""Single source of truth for Clash Royale arena, action, and model input dimensions."""

from __future__ import annotations

ARENA_W: int = 18
"""Arena width in tiles (left to right)."""

ARENA_H: int = 32
"""Arena height in tiles (enemy backline to player backline)."""

NUM_TILES: int = ARENA_W * ARENA_H
"""Total number of discrete spatial placement tiles (18 * 32 = 576)."""

HAND_SIZE: int = 4
"""Number of cards visible in the player's active hand."""

WAIT_ACTION: int = HAND_SIZE
"""Action index representing 'wait / do not play a card this step'."""

NUM_CARD_ACTIONS: int = HAND_SIZE + 1
"""Total discrete card head choices (4 hand slots + WAIT)."""

DECK_SIZE: int = 8
"""Number of cards in a full Clash Royale deck."""

MAX_ELIXIR: float = 10.0
"""Maximum storable elixir in a match."""

GRID_CHANNELS: int = 12
"""Number of spatial observation tensor channels."""

CARD_FEATURE_DIM: int = 10
"""Number of scalar features per card in hand."""

SCALAR_DIM: int = 10 + HAND_SIZE * CARD_FEATURE_DIM + 2
"""Total scalar observation vector length (52)."""
