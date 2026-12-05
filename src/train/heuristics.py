"""Scripted tactical Clash Royale baseline agent using prioritized strategy rules."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import numpy as np

from src.env.cards import get_card
from src.env.state_encoder import build_valid_troop_mask
from src.spec import ARENA_H, ARENA_W, WAIT_ACTION

if TYPE_CHECKING:
    from src.env.sim import ClashRoyaleSimEnv
    from src.env.sim.entities import SimEntity

MIN_TROOP_ROW: int = 17
LEFT_LANE_X: float = 3.5
RIGHT_LANE_X: float = 14.5
CENTER_X: float = 9.0
SPELL_MIN_RADIUS: float = 2.0
FIREBALL_HIGH_HP: float = 400.0
TANK_MIN_HP: float = 1500.0
GIANT_PUSH_ELIXIR: float = 8.5
OPP_THREAT_Y: float = 16.0
MIN_SPELL_CLUSTER: int = 2
HALF_PROB: float = 0.5
CROSS_RIVER_THREAT_Y: float = 13.5


def clamp_troop_tile(valid_mask: np.ndarray, tx: float, ty: float) -> int:
    """Clamp target coordinates to the nearest legal troop drop tile index."""
    ix = int(np.clip(round(tx), 0, ARENA_W - 1))
    iy = int(np.clip(round(ty), MIN_TROOP_ROW, ARENA_H - 1))
    if valid_mask[iy, ix]:
        return iy * ARENA_W + ix
    legal = np.argwhere(valid_mask)
    dists = np.abs(legal[:, 1] - ix) + np.abs(legal[:, 0] - iy)
    best = legal[int(np.argmin(dists))]
    return int(best[0] * ARENA_W + best[1])


@dataclass(frozen=True)
class TacticalContext:
    """Precomputed board snapshot passed through tactical heuristic rules."""

    env: ClashRoyaleSimEnv
    hand: list[str]
    elixir: float
    affordable: list[int]
    valid_mask: np.ndarray
    enemies: list[SimEntity]
    threats: list[SimEntity]


class TacticalRule(Protocol):
    """Priority-ordered heuristic rule returning (card_slot, tile_idx) or None."""

    def evaluate(self, ctx: TacticalContext) -> tuple[int, int] | None:
        """Return an action tuple if the rule fires, otherwise None."""
        ...


def _spell_target(enemies: list[SimEntity], card_name: str, rad: float) -> tuple[int, int] | None:
    """Return (tx, ty) for an AoE spell if value condition is met, else None."""
    for enemy in enemies:
        nearby = 0
        for other in enemies:
            if np.hypot(other.x - enemy.x, other.y - enemy.y) <= rad:
                nearby += 1
        high_fb = card_name == "Fireball" and enemy.hp >= FIREBALL_HIGH_HP and enemy.y >= OPP_THREAT_Y
        if nearby >= MIN_SPELL_CLUSTER or high_fb:
            return int(np.clip(round(enemy.x), 0, ARENA_W - 1)), int(np.clip(round(enemy.y), 0, ARENA_H - 1))
    return None


class SpellValueRule:
    """Cast AoE spells on clustered enemies or high-HP threats on our half."""

    def evaluate(self, ctx: TacticalContext) -> tuple[int, int] | None:
        """Return spell drop when 2+ enemies bunch or a high-HP target crosses river."""
        if not ctx.enemies:
            return None
        for slot in ctx.affordable:
            card = get_card(ctx.hand[slot])
            if card["card_type"] != "spell":
                continue
            rad = max(float(card["splash_radius"]), SPELL_MIN_RADIUS)
            hit = _spell_target(ctx.enemies, str(card["name"]), rad)
            if hit is not None:
                return slot, hit[1] * ARENA_W + hit[0]
        return None


class CenterPullRule:
    """Defend incoming threats with center-pull or ranged tower support."""

    @staticmethod
    def _def_score(hand: list[str], idx: int, threat: SimEntity) -> float:
        """Score a hand card for defending against the highest-HP incoming threat."""
        card = get_card(hand[idx])
        if threat.is_flying and card["targets"] == "ground":
            return -10.0
        if card["role"] in ("splash", "mini_tank"):
            return 3.0
        if card["role"] == "ranged":
            return 2.0
        return 0.5

    def evaluate(self, ctx: TacticalContext) -> tuple[int, int] | None:
        """Place the highest-scoring defender to pull or snipe the primary threat."""
        non_spells = [i for i in ctx.affordable if get_card(ctx.hand[i])["card_type"] != "spell"]
        if not ctx.threats or not non_spells:
            return None
        threat = max(ctx.threats, key=lambda u: u.hp)
        best_slot = max(non_spells, key=lambda idx: self._def_score(ctx.hand, idx, threat))
        if self._def_score(ctx.hand, best_slot, threat) <= 0:
            return None
        card = get_card(ctx.hand[best_slot])
        if card["role"] == "ranged":
            pull_x = LEFT_LANE_X if threat.x < CENTER_X else RIGHT_LANE_X
            pull_y = max(threat.y + 4.5, 22.0)
        else:
            pull_x = 8.5 if threat.x < CENTER_X else 9.5
            pull_y = max(threat.y + 2.0, 20.0)
        return best_slot, clamp_troop_tile(ctx.valid_mask, pull_x, pull_y)


class SupportTankRule:
    """Back up an existing friendly high-HP tank with ranged or splash units."""

    def evaluate(self, ctx: TacticalContext) -> tuple[int, int] | None:
        """Deploy ranged/splash support behind the first friendly tank."""
        tanks = [e for e in ctx.env.entities if e.team == 0 and e.max_hp >= TANK_MIN_HP]
        if not tanks:
            return None
        support = [i for i in ctx.affordable if get_card(ctx.hand[i])["role"] in ("ranged", "splash")]
        if not support:
            return None
        tank = tanks[0]
        return support[0], clamp_troop_tile(ctx.valid_mask, tank.x, max(tank.y + 2.0, 18.0))


def _pick_back_lane(env: ClashRoyaleSimEnv) -> float:
    """Choose left or right back-lane x coordinate using environment RNG."""
    return LEFT_LANE_X if env.rng.random() < HALF_PROB else RIGHT_LANE_X


def _first_matching_slot(ctx: TacticalContext, predicate: object) -> int | None:
    """Return first affordable slot whose card satisfies predicate(card)."""
    for idx in ctx.affordable:
        if callable(predicate) and predicate(get_card(ctx.hand[idx])):
            return idx
    return None


class GiantPushRule:
    """Initiate a slow push from behind the King Tower when elixir >= 8.5."""

    def evaluate(self, ctx: TacticalContext) -> tuple[int, int] | None:
        """Play a tank or non-spell troop in the back at high elixir."""
        if ctx.elixir < GIANT_PUSH_ELIXIR:
            return None
        tank_slot = _first_matching_slot(ctx, lambda c: c["role"] == "tank")
        if tank_slot is not None:
            return tank_slot, clamp_troop_tile(ctx.valid_mask, _pick_back_lane(ctx.env), 29.0)
        troop_slot = _first_matching_slot(ctx, lambda c: c["card_type"] != "spell")
        if troop_slot is not None:
            return troop_slot, clamp_troop_tile(ctx.valid_mask, _pick_back_lane(ctx.env), 26.0)
        return None


def _enemy_tower_alive(env: ClashRoyaleSimEnv, kind: str) -> bool:
    """Return True if the enemy princess tower of kind is still standing."""
    return any(tower.team == 1 and tower.kind == kind and tower.hp > 0 for tower in env.towers)


class WaitRule:
    """Fallback rule choosing WAIT to conserve elixir."""

    def evaluate(self, _ctx: TacticalContext) -> tuple[int, int] | None:
        """Return WAIT action."""
        return WAIT_ACTION, 0


TACTICAL_RULES: tuple[TacticalRule, ...] = (
    SpellValueRule(),
    CenterPullRule(),
    SupportTankRule(),
    GiantPushRule(),
    WaitRule(),
)


def _build_context(env: ClashRoyaleSimEnv, hand: list[str], affordable: list[int]) -> TacticalContext:
    """Construct TacticalContext snapshot from current simulator state."""
    enemies: list[SimEntity] = []
    threats: list[SimEntity] = []
    for ent in env.entities:
        if ent.team == 1 and ent.hp > 0:
            enemies.append(ent)
            if ent.y >= CROSS_RIVER_THREAT_Y:
                threats.append(ent)
    return TacticalContext(
        env=env,
        hand=hand,
        elixir=env.player_elixir,
        affordable=affordable,
        valid_mask=build_valid_troop_mask(_enemy_tower_alive(env, "left"), _enemy_tower_alive(env, "right")),
        enemies=enemies,
        threats=threats,
    )


def scripted_tactical_action(env: ClashRoyaleSimEnv) -> tuple[int, int]:
    """Select an action using priority-ordered Clash Royale tactical rules."""
    hand = env.player_hand
    elixir = env.player_elixir
    affordable = [i for i, c in enumerate(hand) if get_card(c)["elixir"] <= elixir + 1e-6]
    if not affordable:
        return WAIT_ACTION, 0

    ctx = _build_context(env, hand, affordable)
    for rule in TACTICAL_RULES:
        action = rule.evaluate(ctx)
        if action is not None:
            return action
    return WAIT_ACTION, 0
