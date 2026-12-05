"""Thin Gymnasium environment shell composing simulator subsystems."""

from __future__ import annotations

from typing import Any, cast  # gymnasium.Env.step info return boundary

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from src.env.cards import OPPONENT_DECK_POOL, PLAYER_DEFAULT_DECK, get_card
from src.env.sim import combat, elixir, opponents, rewards, spawning, spells
from src.env.sim.constants import (
    AGENT_STEP_DT,
    CURRICULUM_MODES,
    CURRICULUM_PROBS,
    CURRICULUM_SELF_PLAY_PROB,
    DEFAULT_REWARD_CFG,
    DOUBLE_ELIXIR_TIME,
    ELIXIR_LEAK_THRESHOLD,
    MATCH_DURATION,
    OPP_INIT_CD_MAX,
    OPP_INIT_CD_MIN,
    OVERTIME_DURATION,
    RANGED_OR_SPLASH_RANGE,
    SIM_TICK_DT,
    STARTING_ELIXIR,
    TILE_CENTER_OFFSET,
    Observation,
    OpponentModelProtocol,
)
from src.env.sim.entities import PendingSpell, SimEntity, SimTower, build_initial_towers
from src.env.state_encoder import (
    ObservationInput,
    TowerSnapshot,
    UnitSnapshot,
    build_valid_troop_mask,
    encode_observation,
)
from src.spec import ARENA_H, ARENA_W, GRID_CHANNELS, NUM_CARD_ACTIONS, NUM_TILES, SCALAR_DIM


class ClashRoyaleSimEnv(gym.Env[Observation, np.ndarray | tuple[int, int]]):
    """Fast vectorized-friendly Clash Royale arena environment."""

    metadata = {"render_modes": []}  # noqa: RUF012 - required by Gymnasium Env API

    def __init__(
        self,
        player_deck: list[str] | None = None,
        opponent_mode: str = "curriculum",
        opponent_model: OpponentModelProtocol | None = None,
        seed: int | None = None,
    ) -> None:
        """Initialize simulation spaces, player deck template, and match counters."""
        super().__init__()
        if opponent_mode not in opponents.OPPONENT_MODES:
            raise ValueError(f"Unknown opponent_mode: {opponent_mode!r}")
        self.player_deck_template = list(player_deck or PLAYER_DEFAULT_DECK)
        self.opponent_mode = opponent_mode
        self.opponent_model = opponent_model
        self.rng = np.random.default_rng(seed)

        self.observation_space = cast(
            spaces.Space[Observation],
            # cast: spaces.Dict lacks the Observation type parameter in Gymnasium stubs.
            spaces.Dict(
                {
                    "grid": spaces.Box(low=-1.0, high=5.0, shape=(GRID_CHANNELS, ARENA_H, ARENA_W), dtype=np.float32),
                    "scalars": spaces.Box(low=-2.0, high=2.0, shape=(SCALAR_DIM,), dtype=np.float32),
                    "card_mask": spaces.MultiBinary(NUM_CARD_ACTIONS),
                    "tile_mask": spaces.MultiBinary((NUM_CARD_ACTIONS, NUM_TILES)),
                }
            ),
        )
        self.action_space = spaces.MultiDiscrete([NUM_CARD_ACTIONS, NUM_TILES])

        self._next_uid = 1
        self.entities: list[SimEntity] = []
        self.towers: list[SimTower] = []
        self.pending_spells: list[PendingSpell] = []
        self.match_time = 0.0
        self.in_overtime = False
        self.player_elixir = STARTING_ELIXIR
        self.enemy_elixir = STARTING_ELIXIR
        self.player_hand: list[str] = []
        self.player_queue: list[str] = []
        self.enemy_hand: list[str] = []
        self.enemy_queue: list[str] = []
        self.enemy_cooldown = 0.0
        self.active_opp_policy = "balanced"

    def _select_opponent_policy(self) -> str:
        """Select active opponent strategy for the match."""
        if self.opponent_mode == "curriculum":
            if self.opponent_model is not None and self.rng.random() < CURRICULUM_SELF_PLAY_PROB:
                return "self_play"
            return str(self.rng.choice(list(CURRICULUM_MODES), p=list(CURRICULUM_PROBS)))
        return self.opponent_mode

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, object] | None = None,  # noqa: ARG002 - required by Gymnasium Env API
    ) -> tuple[Observation, dict[str, object]]:
        """Reset match state and return the initial observation and info dict."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self._next_uid = 1
        self.entities = []
        self.pending_spells = []
        self.match_time = 0.0
        self.in_overtime = False
        self.player_elixir = STARTING_ELIXIR
        self.enemy_elixir = STARTING_ELIXIR
        self.player_hand, self.player_queue = spawning.init_deck(self.player_deck_template, self.rng)

        opp_deck_name = str(self.rng.choice(list(OPPONENT_DECK_POOL.keys())))
        self.enemy_hand, self.enemy_queue = spawning.init_deck(OPPONENT_DECK_POOL[opp_deck_name], self.rng)
        self.enemy_cooldown = float(self.rng.uniform(OPP_INIT_CD_MIN, OPP_INIT_CD_MAX))
        self.active_opp_policy = self._select_opponent_policy()
        self.towers = build_initial_towers()
        return self._get_obs(), {}

    def _spawn_card(self, team: int, card_name: str, x: float, y: float) -> bool:
        """Deduct elixir and spawn spell or unit entities on the arena."""
        card = get_card(card_name)
        current_elixir = self.player_elixir if team == 0 else self.enemy_elixir
        if not elixir.can_afford(current_elixir, float(card["elixir"])):
            return False
        if team == 0:
            self.player_elixir -= float(card["elixir"])
        else:
            self.enemy_elixir -= float(card["elixir"])

        if card["card_type"] == "spell":
            self.pending_spells.append(spawning.build_pending_spell(team, card_name, card, x, y))
            return True
        spawned, self._next_uid = spawning.spawn_unit_entities(team, card_name, card, (x, y), self._next_uid)
        self.entities.extend(spawned)
        return True

    def _play_hand_slot(self, team: int, slot: int, x: float, y: float) -> bool:
        """Play a card from the team's hand slot and rotate the card cycle."""
        hand = self.player_hand if team == 0 else self.enemy_hand
        queue = self.player_queue if team == 0 else self.enemy_queue
        if slot < 0 or slot >= len(hand):
            return False
        if not self._spawn_card(team, hand[slot], x, y):
            return False
        return spawning.cycle_hand_slot(hand, queue, slot)

    def _step_opponent(self) -> None:
        """Advance enemy cooldown and execute one step of the active opponent policy."""
        self.enemy_cooldown -= SIM_TICK_DT
        if self.enemy_cooldown > 0:
            return
        policy = opponents.OPPONENT_POLICIES.get(self.active_opp_policy)
        if policy is None:
            raise ValueError(f"Unsupported active opponent policy: {self.active_opp_policy!r}")
        policy(self)

    def _tick_physics(self, dt: float) -> tuple[float, float]:
        """Advance elixir, spells, entity AI/combat, and towers by dt."""
        rate = elixir.elixir_regen_rate(self.match_time, self.in_overtime)
        self.player_elixir = elixir.regenerate_elixir(self.player_elixir, rate, dt)
        self.enemy_elixir = elixir.regenerate_elixir(self.enemy_elixir, rate, dt)
        self.match_time += dt

        self.pending_spells, p_spell_hits = spells.resolve_pending_spells(
            self.pending_spells, self.entities, self.towers, dt
        )
        entity_by_uid = {ent.uid: ent for ent in self.entities if ent.hp > 0}
        tower_by_key = {(t.team, t.kind): t for t in self.towers if t.hp > 0}
        for ent in self.entities:
            combat.step_entity_ai(ent, dt, self.entities, self.towers, entity_by_uid, tower_by_key)
        combat.update_towers(self.towers, self.entities, dt)
        self.entities = [e for e in self.entities if e.hp > 0]
        return p_spell_hits, 0.0

    def _tower_alive(self, kind: str) -> bool:
        """Return True if enemy princess tower of kind is still standing."""
        return any(tower.team == 1 and tower.kind == kind and tower.hp > 0 for tower in self.towers)

    def _apply_player_action(self, card_slot: int, tile_x: int, tile_y: int) -> tuple[bool, bool, float, float]:
        """Attempt player card drop; returns (played_card, played_spell, invalid_penalty, def_bonus)."""
        if card_slot not in (0, 1, 2, 3):
            return False, False, 0.0, 0.0
        card = get_card(self.player_hand[card_slot])
        valid_mask = build_valid_troop_mask(self._tower_alive("left"), self._tower_alive("right"))
        is_legal = (card["card_type"] == "spell") or bool(valid_mask[tile_y, tile_x])
        if not (is_legal and elixir.can_afford(self.player_elixir, float(card["elixir"]))):
            return False, False, DEFAULT_REWARD_CFG.invalid_action_penalty, 0.0

        dx_pos, dy_pos = float(tile_x) + TILE_CENTER_OFFSET, float(tile_y) + TILE_CENTER_OFFSET
        played_card = self._play_hand_slot(0, card_slot, dx_pos, dy_pos)
        played_spell = card["card_type"] == "spell"
        def_bonus = (
            rewards.defense_proximity_bonus(self.entities, dx_pos, dy_pos) if played_card and not played_spell else 0.0
        )
        return played_card, played_spell, 0.0, def_bonus

    def _advance_ticks(self) -> float:
        """Advance opponent and physics sub-ticks for one agent decision interval."""
        total_spell_hits = 0.0
        for _ in range(max(1, round(AGENT_STEP_DT / SIM_TICK_DT))):
            self._step_opponent()
            s_hits, _ = self._tick_physics(SIM_TICK_DT)
            total_spell_hits += s_hits
        return total_spell_hits

    def step(self, action: np.ndarray | tuple[int, int]) -> tuple[Observation, float, bool, bool, dict[str, Any]]:
        """Execute one agent step, advance physics ticks, and return step outputs."""
        card_slot, tile_idx = int(action[0]), int(action[1])
        p_hp_b, e_hp_b, p_cr_b, e_cr_b = combat.tower_totals(self.towers)
        e_ent_b = combat.team_entity_hp(self.entities, 1)
        p_ent_b = combat.team_entity_hp(self.entities, 0)

        played_card, played_spell, invalid_pen, def_bonus = self._apply_player_action(
            card_slot, tile_idx % ARENA_W, tile_idx // ARENA_W
        )
        leak_pen = (
            DEFAULT_REWARD_CFG.elixir_leak_penalty
            if (self.player_elixir >= ELIXIR_LEAK_THRESHOLD and not played_card)
            else 0.0
        )
        total_spell_hits = self._advance_ticks()
        p_hp_a, e_hp_a, p_cr_a, e_cr_a = combat.tower_totals(self.towers)
        e_ent_a = combat.team_entity_hp(self.entities, 1)
        p_ent_a = combat.team_entity_hp(self.entities, 0)
        delta = rewards.StepDelta(
            p_hp_b,
            e_hp_b,
            p_hp_a,
            e_hp_a,
            p_cr_b,
            e_cr_b,
            p_cr_a,
            e_cr_a,
            e_ent_b,
            e_ent_a,
            p_ent_b,
            p_ent_a,
            played_spell,
            total_spell_hits,
            invalid_pen,
            leak_pen,
            def_bonus,
        )
        reward = rewards.compute_step_reward(delta)
        term, trunc, winner, win_bonus, self.in_overtime = rewards.check_termination(
            self.towers, self.match_time, self.in_overtime, (p_cr_a, e_cr_a), (p_hp_a, e_hp_a)
        )
        info: dict[str, Any] = {
            "winner": winner,
            "player_crowns": p_cr_a,
            "enemy_crowns": e_cr_a,
            "player_tower_hp": p_hp_a,
            "enemy_tower_hp": e_hp_a,
            "opponent_policy": self.active_opp_policy,
            "match_time": self.match_time,
        }
        return self._get_obs(), reward + win_bonus, term, trunc, info

    def _get_obs(self) -> Observation:
        """Encode current arena entities, towers, elixir, and hand into tensors."""
        unit_snaps = [
            UnitSnapshot(
                team=e.team,
                x=e.x,
                y=e.y,
                hp=e.hp,
                max_hp=e.max_hp,
                is_flying=e.is_flying,
                is_ranged_or_splash=(e.range > RANGED_OR_SPLASH_RANGE or e.splash_radius > 0.0),
                targets_buildings=(e.targets == "buildings"),
                is_building=e.is_building,
            )
            for e in self.entities
        ]
        tower_snaps = [
            TowerSnapshot(team=t.team, kind=t.kind, x=t.x, y=t.y, hp=t.hp, max_hp=t.max_hp) for t in self.towers
        ]
        total_dur = MATCH_DURATION + (OVERTIME_DURATION if self.in_overtime else 0.0)
        grid, scalars, card_mask, tile_mask = encode_observation(
            ObservationInput(
                units=unit_snaps,
                towers=tower_snaps,
                player_elixir=self.player_elixir,
                time_remaining=max(0.0, total_dur - self.match_time),
                hand_cards=self.player_hand,
                is_double_elixir=(self.match_time >= DOUBLE_ELIXIR_TIME or self.in_overtime),
                is_overtime=self.in_overtime,
            )
        )
        return {"grid": grid, "scalars": scalars, "card_mask": card_mask, "tile_mask": tile_mask}
