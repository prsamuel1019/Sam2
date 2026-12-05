"""Typed observation, step diagnostic, and opponent protocol definitions."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Protocol, TypedDict

import numpy as np
import torch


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

    def forward_action_and_value(  # noqa: PLR0913, PLR0917 — Gymnasium actor-critic protocol requires these 7 args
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
