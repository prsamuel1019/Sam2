"""Strategy registry for scripted and self-play simulator opponents."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import numpy as np
import torch

from src.env.cards import get_card
from src.env.sim.constants import (
    AGENT_STEP_DT,
    ARENA_MAX_X,
    ARENA_MAX_Y,
    ARENA_MIN_COORD,
    DOUBLE_ELIXIR_TIME,
    LEFT_LANE_X,
    MATCH_DURATION,
    OPP_HALF_Y,
    OVERTIME_DURATION,
    RANGED_OR_SPLASH_RANGE,
    RIGHT_LANE_X,
    TILE_CENTER_OFFSET,
    OpponentModelProtocol,
)
from src.env.sim.elixir import can_afford
from src.env.state_encoder import ObservationInput, TowerSnapshot, UnitSnapshot, encode_observation
from src.model.policy_net import PolicyInputs
from src.spec import ARENA_H, ARENA_W

if TYPE_CHECKING:
    from collections.abc import Callable

    from src.env.sim.entities import SimEntity, SimTower


class SimOpponentView(Protocol):
    """Minimal simulator interface exposed to opponent strategies."""

    rng: np.random.Generator
    enemy_elixir: float
    enemy_cooldown: float
    enemy_hand: list[str]
    entities: list[SimEntity]
    towers: list[SimTower]
    match_time: float
    in_overtime: bool
    opponent_model: OpponentModelProtocol | None

    def _play_hand_slot(self, team: int, slot: int, x: float, y: float) -> bool:
        """Play a card from the specified team's hand slot."""
        ...


class OpponentPolicy(Protocol):
    """Strategy callable executing one opponent decision step."""

    def __call__(self, sim: SimOpponentView) -> None:
        """Inspect sim state and optionally play a card / update enemy_cooldown."""
        ...


def _affordable_slots(sim: SimOpponentView) -> list[int]:
    """Return indices of enemy hand slots currently affordable."""
    return [i for i, c in enumerate(sim.enemy_hand) if can_afford(sim.enemy_elixir, get_card(c)["elixir"])]


def _player_threats(sim: SimOpponentView) -> list[SimEntity]:
    """Return player entities pushing across into the enemy half."""
    return [e for e in sim.entities if e.team == 0 and e.y < OPP_HALF_Y]


def _noop_policy(sim: SimOpponentView) -> None:
    """No-op opponent strategy for controlled unit tests."""


def _self_play_policy(sim: SimOpponentView) -> None:
    """Run neural opponent model on mirrored 18x32 arena observation."""
    if sim.opponent_model is None:
        return
    unit_snaps = [
        UnitSnapshot(
            team=1 - e.team,
            x=(ARENA_W - 1.0) - e.x,
            y=(ARENA_H - 1.0) - e.y,
            hp=e.hp,
            max_hp=e.max_hp,
            is_flying=e.is_flying,
            is_ranged_or_splash=(e.range > RANGED_OR_SPLASH_RANGE or e.splash_radius > 0.0),
            targets_buildings=(e.targets == "buildings"),
            is_building=e.is_building,
        )
        for e in sim.entities
    ]
    kind_flip = {"left": "right", "right": "left", "king": "king"}
    tower_snaps = [
        TowerSnapshot(
            team=1 - t.team,
            kind=kind_flip[t.kind],
            x=(ARENA_W - 1.0) - t.x,
            y=(ARENA_H - 1.0) - t.y,
            hp=t.hp,
            max_hp=t.max_hp,
        )
        for t in sim.towers
    ]
    total_dur = MATCH_DURATION + (OVERTIME_DURATION if sim.in_overtime else 0.0)
    grid, scal, cm, tm = encode_observation(
        ObservationInput(
            units=unit_snaps,
            towers=tower_snaps,
            player_elixir=sim.enemy_elixir,
            time_remaining=max(0.0, total_dur - sim.match_time),
            hand_cards=sim.enemy_hand,
            is_double_elixir=(sim.match_time >= DOUBLE_ELIXIR_TIME or sim.in_overtime),
            is_overtime=sim.in_overtime,
        )
    )
    device = next(sim.opponent_model.parameters()).device
    with torch.no_grad():
        out = sim.opponent_model.forward_action_and_value(
            PolicyInputs(
                grid=torch.from_numpy(grid).unsqueeze(0).to(device),
                scalars=torch.from_numpy(scal).unsqueeze(0).to(device),
                card_mask=torch.from_numpy(cm).unsqueeze(0).bool().to(device),
                tile_mask=torch.from_numpy(tm).unsqueeze(0).bool().to(device),
            ),
            deterministic=False,
        )
    c_act = int(out["card_action"][0])
    if c_act in (0, 1, 2, 3):
        t_act = int(out["tile_action"][0])
        mx, my = t_act % ARENA_W, t_act // ARENA_W
        real_x = float(np.clip((ARENA_W - 1.0) - float(mx) + TILE_CENTER_OFFSET, ARENA_MIN_COORD, ARENA_MAX_X))
        real_y = float(np.clip((ARENA_H - 1.0) - float(my) + TILE_CENTER_OFFSET, ARENA_MIN_COORD, ARENA_MAX_Y))
        sim._play_hand_slot(1, c_act, real_x, real_y)
    sim.enemy_cooldown = AGENT_STEP_DT


def _random_policy(sim: SimOpponentView) -> None:
    """Play random affordable cards at random enemy-side coordinates."""
    affordable = _affordable_slots(sim)
    if not affordable:
        return
    slot = int(sim.rng.choice(affordable))
    card = get_card(sim.enemy_hand[slot])
    tx = float(sim.rng.uniform(1.0, ARENA_W - 2.0))
    max_y = ARENA_H - 2.0 if card["card_type"] == "spell" else 14.0
    min_y = 1.0 if card["card_type"] == "spell" else 3.0
    ty = float(sim.rng.uniform(min_y, max_y))
    sim._play_hand_slot(1, slot, tx, ty)
    sim.enemy_cooldown = float(sim.rng.uniform(1.2, 3.0))


@dataclass(frozen=True)
class OpponentTuning:
    """Named elixir and probability thresholds for scripted opponent policies."""

    half_prob: float = 0.5
    bridge_spam_elixir: float = 4.0
    heavy_defend_elixir: float = 3.0
    heavy_push_elixir: float = 8.0
    balanced_push_elixir: float = 7.0


OPP_TUNING = OpponentTuning()


def _bridge_spam_policy(sim: SimOpponentView) -> None:
    """Pressure the bridges rapidly once elixir reaches 4.0."""
    affordable = _affordable_slots(sim)
    if not affordable or sim.enemy_elixir < OPP_TUNING.bridge_spam_elixir:
        return
    slot = int(sim.rng.choice(affordable))
    lane_x = LEFT_LANE_X if sim.rng.random() < OPP_TUNING.half_prob else RIGHT_LANE_X
    card = get_card(sim.enemy_hand[slot])
    ty = 25.0 if card["card_type"] == "spell" else 13.8
    sim._play_hand_slot(1, slot, lane_x + float(sim.rng.uniform(-0.8, 0.8)), ty)
    sim.enemy_cooldown = float(sim.rng.uniform(1.0, 2.0))


def _heavy_push_policy(sim: SimOpponentView) -> None:
    """Defend threats cheaply or build an 8-elixir tank push from the back."""
    affordable = _affordable_slots(sim)
    if not affordable:
        return
    threats = _player_threats(sim)
    if threats and sim.enemy_elixir >= OPP_TUNING.heavy_defend_elixir:
        threat = max(threats, key=lambda u: u.hp)
        slot = int(sim.rng.choice(affordable))
        card = get_card(sim.enemy_hand[slot])
        ty = float(np.clip(threat.y, 3.0, 14.0)) if card["card_type"] != "spell" else threat.y
        sim._play_hand_slot(1, slot, threat.x, ty)
        sim.enemy_cooldown = 1.6
    elif sim.enemy_elixir >= OPP_TUNING.heavy_push_elixir:
        tank_roles = ("tank", "win_con", "mini_tank")
        tanks = [i for i in affordable if get_card(sim.enemy_hand[i])["role"] in tank_roles]
        slot = int(tanks[0]) if tanks else int(affordable[0])
        lane_x = LEFT_LANE_X if sim.rng.random() < OPP_TUNING.half_prob else RIGHT_LANE_X
        sim._play_hand_slot(1, slot, lane_x, 4.0)
        sim.enemy_cooldown = 1.5


def _balanced_defend(sim: SimOpponentView, affordable: list[int], threats: list[SimEntity]) -> None:
    """Defend incoming player threats with the lowest-y threat targeted."""
    threat = min(threats, key=lambda u: u.y)
    non_spells = [i for i in affordable if get_card(sim.enemy_hand[i])["card_type"] != "spell"]
    slot = int(sim.rng.choice(non_spells or affordable))
    card = get_card(sim.enemy_hand[slot])
    ty = threat.y if card["card_type"] == "spell" else float(np.clip(threat.y - 2.0, 4.0, 14.0))
    tx = float(np.clip(threat.x + sim.rng.uniform(-1.0, 1.0), 1.5, ARENA_W - 2.5))
    sim._play_hand_slot(1, slot, tx, ty)
    sim.enemy_cooldown = 1.6


def _balanced_push(sim: SimOpponentView, affordable: list[int]) -> None:
    """Launch a backline/bridge push when elixir reaches 7.0."""
    slot = int(sim.rng.choice(affordable))
    card = get_card(sim.enemy_hand[slot])
    lane_x = LEFT_LANE_X if sim.rng.random() < OPP_TUNING.half_prob else RIGHT_LANE_X
    ty = PLAYER_T_Y if card["card_type"] == "spell" else (4.5 if card["role"] == "tank" else 13.0)
    sim._play_hand_slot(1, slot, lane_x, ty)
    sim.enemy_cooldown = 1.8


def _balanced_policy(sim: SimOpponentView) -> None:
    """Defend incoming threats first, otherwise build a push at 7+ elixir."""
    affordable = _affordable_slots(sim)
    if not affordable:
        return
    threats = _player_threats(sim)
    if threats:
        _balanced_defend(sim, affordable, threats)
    elif sim.enemy_elixir >= OPP_TUNING.balanced_push_elixir:
        _balanced_push(sim, affordable)


PLAYER_T_Y: float = 25.5

OPPONENT_POLICIES: dict[str, Callable[[SimOpponentView], None]] = {
    "noop": _noop_policy,
    "self_play": _self_play_policy,
    "random": _random_policy,
    "bridge_spam": _bridge_spam_policy,
    "heavy_push": _heavy_push_policy,
    "balanced": _balanced_policy,
}

OPPONENT_MODES: frozenset[str] = frozenset(OPPONENT_POLICIES) | frozenset({"curriculum"})
