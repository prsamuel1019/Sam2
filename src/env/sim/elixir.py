"""Elixir regeneration and spending helpers."""

from __future__ import annotations

from src.env.sim.constants import (
    DOUBLE_ELIXIR_PERIOD,
    DOUBLE_ELIXIR_TIME,
    ELIXIR_EPSILON,
    MAX_ELIXIR,
    SINGLE_ELIXIR_PERIOD,
)


def elixir_regen_rate(match_time: float, in_overtime: bool) -> float:
    """Return elixir regeneration per second for single or double elixir."""
    period = DOUBLE_ELIXIR_PERIOD if (match_time >= DOUBLE_ELIXIR_TIME or in_overtime) else SINGLE_ELIXIR_PERIOD
    return 1.0 / period


def regenerate_elixir(current: float, rate: float, dt: float) -> float:
    """Advance elixir by rate * dt capped at MAX_ELIXIR."""
    return min(MAX_ELIXIR, current + rate * dt)


def can_afford(current_elixir: float, cost: float) -> bool:
    """Return True when current elixir covers cost within floating-point tolerance."""
    return current_elixir + ELIXIR_EPSILON >= cost
