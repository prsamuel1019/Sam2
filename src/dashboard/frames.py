"""Shared inference helper and WebSocket frame payload builder."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from src.env.cards import get_card, get_card_db
from src.env.sim import MATCH_DURATION, OVERTIME_DURATION, ClashRoyaleSimEnv
from src.env.sim.constants import DOUBLE_ELIXIR_TIME
from src.model.policy_net import PolicyInputs
from src.spec import ARENA_W

if TYPE_CHECKING:
    from src.dashboard.model_loader import ModelBundle
    from src.dashboard.schemas import ArenaFrame, HandCardMeta, SpellFrame, TowerFrame, UnitFrame
    from src.env.sim.types import Observation
    from src.env.state_encoder import UnitSnapshot
    from src.live.vision_extractor import VisionObservation

LIVE_TANK_MIN_HP: float = 1800.0
LIVE_SWARM_MAX_HP: float = 450.0

FALLBACK_CARD_META: HandCardMeta = {
    "name": "",
    "elixir": 3,
    "role": "troop",
    "card_type": "troop",
    "is_flying": False,
}
HEATMAP_DECIMALS: int = 4
PROB_DECIMALS: int = 3
LATENCY_DECIMALS: int = 2


@dataclass(frozen=True)
class StepInference:
    """Outputs from one ClashPolicyNet inference call."""

    card_action: int
    tile_x: int
    tile_y: int
    latency_ms: float
    card_probs: list[float]
    heatmap: list[list[float]]


@dataclass(frozen=True)
class ModelInfo:
    """Checkpoint name and parameter count displayed in dashboard KPI cards."""

    ckpt_name: str
    param_count: int


@dataclass(frozen=True)
class MatchOutcome:
    """Crown counts and match winner status for simulated HUD frames."""

    player_crowns: int
    enemy_crowns: int
    winner: int


@dataclass(frozen=True)
class HandState:
    """Player hand and next-card queue snapshot for HUD frame serialization."""

    hand_before: list[str]
    next_card: str


@dataclass(frozen=True)
class WindowStatus:
    """Live emulator/game window detection and auto-play execution telemetry."""

    title: str
    found: bool
    auto_play: bool
    executed: bool


def hand_metadata(hand: list[str]) -> list[HandCardMeta]:
    """Build card cost, role, and flying metadata dictionaries for each card in hand."""
    items: list[HandCardMeta] = []
    db = get_card_db()
    for name in hand:
        c = db.get(name)
        if c is None:
            items.append({**FALLBACK_CARD_META, "name": name})
        else:
            items.append(
                {
                    "name": name,
                    "elixir": int(c["elixir"]),
                    "role": str(c["role"]),
                    "card_type": str(c["card_type"]),
                    "is_flying": bool(c["is_flying"]),
                }
            )
    return items


def infer_step(bundle: ModelBundle, obs: Observation | VisionObservation) -> StepInference:
    """Run one forward inference step and return action, latency, probs, and heatmap."""
    t0 = time.perf_counter()
    with torch.no_grad():
        out = bundle.model.predict_with_heatmap(
            PolicyInputs(
                grid=torch.from_numpy(obs["grid"]).unsqueeze(0).to(bundle.device),
                scalars=torch.from_numpy(obs["scalars"]).unsqueeze(0).to(bundle.device),
                card_mask=torch.from_numpy(obs["card_mask"]).unsqueeze(0).bool().to(bundle.device),
                tile_mask=torch.from_numpy(obs["tile_mask"]).unsqueeze(0).bool().to(bundle.device),
            ),
            deterministic=False,
        )
    latency_ms = round((time.perf_counter() - t0) * 1000.0, LATENCY_DECIMALS)
    c_act = int(out["card_action"][0])
    t_act = int(out["tile_action"][0])
    return StepInference(
        card_action=c_act,
        tile_x=t_act % ARENA_W,
        tile_y=t_act // ARENA_W,
        latency_ms=latency_ms,
        card_probs=[round(float(x), PROB_DECIMALS) for x in out["card_probs"][0].cpu().tolist()],
        heatmap=out["preview_heatmap"].cpu().numpy().round(HEATMAP_DECIMALS).tolist(),
    )


def build_sim_frame(
    env: ClashRoyaleSimEnv,
    hand_state: HandState,
    inf: StepInference,
    model_info: ModelInfo,
    outcome: MatchOutcome,
) -> ArenaFrame:
    """Build a complete ArenaFrame payload from simulator state."""
    hand_before, next_card = hand_state.hand_before, hand_state.next_card
    ckpt_name, param_count = model_info.ckpt_name, model_info.param_count
    p_crowns, e_crowns, winner = outcome.player_crowns, outcome.enemy_crowns, outcome.winner
    total_dur = MATCH_DURATION + (OVERTIME_DURATION if env.in_overtime else 0.0)
    uid_pos = {e.uid: (round(e.x, 2), round(e.y, 2)) for e in env.entities}
    units: list[UnitFrame] = [
        {
            "team": e.team,
            "name": e.name,
            "role": str(get_card(e.name)["role"]),
            "is_flying": e.is_flying,
            "x": round(e.x, 2),
            "y": round(e.y, 2),
            "hp": round(e.hp),
            "max_hp": round(e.max_hp),
            "deploying": e.deploy_timer > 0,
            "target_pos": uid_pos.get(e.locked_uid) if e.locked_uid is not None else None,
        }
        for e in env.entities
    ]
    spells: list[SpellFrame] = [
        {"team": sp.team, "name": sp.name, "x": round(sp.x, 2), "y": round(sp.y, 2), "radius": sp.radius}
        for sp in env.pending_spells
    ]
    towers: list[TowerFrame] = [
        {
            "team": t.team,
            "kind": t.kind,
            "x": t.x,
            "y": t.y,
            "hp": round(t.hp),
            "max_hp": round(t.max_hp),
            "active": t.active,
        }
        for t in env.towers
    ]
    return {
        "mode": "sim",
        "checkpoint": ckpt_name,
        "param_count": param_count,
        "latency_ms": inf.latency_ms,
        "elixir": round(float(env.player_elixir), 2),
        "match_time": round(float(env.match_time), 1),
        "time_remaining": round(max(0.0, total_dur - env.match_time), 1),
        "is_double_elixir": bool(env.match_time >= DOUBLE_ELIXIR_TIME or env.in_overtime),
        "opponent_policy": env.active_opp_policy,
        "hand": hand_before,
        "hand_meta": hand_metadata(hand_before),
        "ready": [env.player_elixir + 1e-6 >= get_card(c)["elixir"] for c in hand_before],
        "next_card": next_card,
        "card_action": inf.card_action,
        "tile_x": inf.tile_x,
        "tile_y": inf.tile_y,
        "card_probs": inf.card_probs,
        "heatmap": inf.heatmap,
        "units": units,
        "spells": spells,
        "towers": towers,
        "crowns": [p_crowns, e_crowns],
        "winner": winner,
    }


def _live_unit_meta(u: UnitSnapshot) -> tuple[str, str]:
    """Infer display label and role icon for a live OpenCV-detected unit."""
    if u.hp >= LIVE_TANK_MIN_HP:
        return ("Ally Tank" if u.team == 0 else "Enemy Tank"), "tank"
    if u.hp <= LIVE_SWARM_MAX_HP:
        return ("Ally Swarm" if u.team == 0 else "Enemy Swarm"), "swarm"
    return ("Ally" if u.team == 0 else "Enemy"), "troop"


def build_real_frame(
    obs: VisionObservation,
    next_card: str,
    inf: StepInference,
    model_info: ModelInfo,
    window_status: WindowStatus,
) -> ArenaFrame:
    """Build a complete ArenaFrame payload from live OpenCV vision state."""
    hand = list(obs["hand"])
    ready = obs["ready"]
    elixir_val = float(obs["elixir"])
    units_snaps = obs["units"]
    tower_snaps = obs["towers"]
    ckpt_name, param_count = model_info.ckpt_name, model_info.param_count
    win_title, window_found, auto_play, executed = (
        window_status.title,
        window_status.found,
        window_status.auto_play,
        window_status.executed,
    )
    units: list[UnitFrame] = [
        {
            "team": u.team,
            "name": _live_unit_meta(u)[0],
            "role": _live_unit_meta(u)[1],
            "is_flying": u.is_flying,
            "x": round(u.x, 1),
            "y": round(u.y, 1),
            "hp": round(u.hp),
            "max_hp": round(u.max_hp),
        }
        for u in units_snaps
    ]
    towers: list[TowerFrame] = [
        {"team": t.team, "kind": t.kind, "x": t.x, "y": t.y, "hp": round(t.hp), "max_hp": round(t.max_hp)}
        for t in tower_snaps
    ]
    return {
        "mode": "real",
        "window_title": win_title,
        "window_found": window_found,
        "auto_play": auto_play,
        "checkpoint": ckpt_name,
        "param_count": param_count,
        "latency_ms": inf.latency_ms,
        "elixir": round(elixir_val, 2),
        "match_time": 0.0,
        "time_remaining": 180.0,
        "is_double_elixir": False,
        "opponent_policy": "Real Clash Royale",
        "hand": hand,
        "hand_meta": hand_metadata(hand),
        "ready": ready,
        "next_card": next_card,
        "card_action": inf.card_action,
        "tile_x": inf.tile_x,
        "tile_y": inf.tile_y,
        "executed": executed,
        "card_probs": inf.card_probs,
        "heatmap": inf.heatmap,
        "units": units,
        "spells": [],
        "towers": towers,
        "crowns": [
            sum(1 for t in tower_snaps if t.team == 1 and t.hp <= 0),
            sum(1 for t in tower_snaps if t.team == 0 and t.hp <= 0),
        ],
        "winner": -2,
    }
