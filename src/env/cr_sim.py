"""Compatibility re-export facade for the modular src.env.sim package."""

from __future__ import annotations

from src.env.sim import (
    AGENT_STEP_DT,
    MATCH_DURATION,
    MAX_ELIXIR,
    OPPONENT_MODES,
    OVERTIME_DURATION,
    SIM_TICK_DT,
    ClashRoyaleSimEnv,
    Observation,
    OpponentModelProtocol,
    PendingSpell,
    SimEntity,
    SimTower,
    StepInfo,
)

__all__ = [
    "AGENT_STEP_DT",
    "MATCH_DURATION",
    "MAX_ELIXIR",
    "OPPONENT_MODES",
    "OVERTIME_DURATION",
    "SIM_TICK_DT",
    "ClashRoyaleSimEnv",
    "Observation",
    "OpponentModelProtocol",
    "PendingSpell",
    "SimEntity",
    "SimTower",
    "StepInfo",
]
