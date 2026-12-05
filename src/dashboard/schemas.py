"""Pydantic request schemas and TypedDict payload models for dashboard frames."""

from __future__ import annotations

from typing import Annotated, TypedDict

from pydantic import BaseModel, Field


class DeckUpdateRequest(BaseModel):
    """Request body for updating the active 8-card deck."""

    deck: list[Annotated[str, Field(min_length=1, max_length=40)]] = Field(min_length=8, max_length=8)


class CaptureTemplateRequest(BaseModel):
    """Request body for capturing a card artwork template from a live slot."""

    slot: int = Field(ge=0, le=3)
    card_name: str = Field(min_length=1, max_length=40)


class HandCardMeta(TypedDict):
    """Card metadata rendered in the 4-card hand dock."""

    name: str
    elixir: int
    role: str
    card_type: str
    is_flying: bool


class UnitFrame(TypedDict, total=False):
    """Serialized unit state for canvas rendering."""

    team: int
    name: str
    role: str
    is_flying: bool
    x: float
    y: float
    hp: int
    max_hp: int
    deploying: bool
    target_pos: tuple[float, float] | None


class SpellFrame(TypedDict):
    """Serialized pending spell circle for canvas rendering."""

    team: int
    name: str
    x: float
    y: float
    radius: float


class TowerFrame(TypedDict, total=False):
    """Serialized tower HP and activation state."""

    team: int
    kind: str
    x: float
    y: float
    hp: int
    max_hp: int
    active: bool


class ArenaFrame(TypedDict, total=False):
    """WebSocket JSON payload sent to the War Room dashboard."""

    mode: str
    window_title: str
    window_found: bool
    auto_play: bool
    checkpoint: str
    param_count: int
    latency_ms: float
    elixir: float
    match_time: float
    time_remaining: float
    is_double_elixir: bool
    opponent_policy: str
    hand: list[str]
    hand_meta: list[HandCardMeta]
    ready: list[bool]
    next_card: str
    card_action: int
    tile_x: int
    tile_y: int
    executed: bool
    card_probs: list[float]
    heatmap: list[list[float]]
    units: list[UnitFrame]
    spells: list[SpellFrame]
    towers: list[TowerFrame]
    crowns: list[int]
    winner: int


class BaselineEntry(TypedDict):
    """Benchmark evaluation summary row serialized in logs/baseline_eval.json."""

    name: str
    episodes: int
    win_rate: float
    wins: int
    losses: int
    draws: int
    mean_reward: float
    avg_player_crowns: float
    avg_enemy_crowns: float
    mean_latency_ms: float


class WsCommand(TypedDict, total=False):
    """Inbound WebSocket JSON control message from dashboard client."""

    action: str
    enabled: bool
    csrf_token: str
