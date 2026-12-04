"""Fast headless 18x32 Clash Royale simulator for from-scratch RL training."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from src.env.cards import OPPONENT_DECK_POOL, PLAYER_DEFAULT_DECK, get_card
from src.env.state_encoder import (
    ARENA_H,
    ARENA_W,
    GRID_CHANNELS,
    KING_MAX_HP,
    NUM_TILES,
    PRINCESS_MAX_HP,
    SCALAR_DIM,
    TowerSnapshot,
    UnitSnapshot,
    build_valid_troop_mask,
    encode_observation,
)

SIM_TICK_DT = 0.2  # physics sub-step (seconds)
AGENT_STEP_DT = 0.4  # decision interval (2.5 Hz)
MATCH_DURATION = 180.0
OVERTIME_DURATION = 60.0
MAX_ELIXIR = 10.0

OPPONENT_MODES: frozenset[str] = frozenset(
    {"curriculum", "self_play", "bridge_spam", "heavy_push", "balanced", "random", "noop"}
)


@dataclass
class SimEntity:
    uid: int
    team: int  # 0 = player (bottom, moves up toward y=0), 1 = enemy (top, moves down toward y=31)
    name: str
    x: float
    y: float
    hp: float
    max_hp: float
    damage: float
    hit_speed: float
    speed: float
    range: float
    is_flying: bool
    targets: str  # "ground", "air_and_ground", "buildings"
    splash_radius: float
    stun_duration: float
    is_building: bool
    lifetime: float
    is_kamikaze: bool
    sight_range: float = 5.5
    deploy_timer: float = 1.0
    attack_cd: float = 0.2
    stun_timer: float = 0.0
    locked_uid: int | None = None
    locked_tower: str | None = None


@dataclass
class SimTower:
    team: int
    kind: str  # "left", "right", "king"
    x: float
    y: float
    hp: float
    max_hp: float
    damage: float = 109.0
    hit_speed: float = 0.8
    range: float = 7.5
    active: bool = True
    attack_cd: float = 0.0


@dataclass
class PendingSpell:
    team: int
    name: str
    x: float
    y: float
    damage: float
    tower_damage: float
    radius: float
    targets: str
    stun_duration: float
    timer: float


class ClashRoyaleSimEnv(gym.Env):
    """Fast vectorized-friendly Clash Royale arena environment."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        player_deck: list[str] | None = None,
        opponent_mode: str = "curriculum",
        opponent_model: Any | None = None,
        seed: int | None = None,
    ) -> None:
        """Initialize simulation spaces, player deck template, and match counters."""
        super().__init__()
        self.player_deck_template = list(player_deck or PLAYER_DEFAULT_DECK)
        self.opponent_mode = opponent_mode
        self.opponent_model = opponent_model
        self.rng = np.random.default_rng(seed)

        self.observation_space = spaces.Dict(
            {
                "grid": spaces.Box(low=-1.0, high=5.0, shape=(GRID_CHANNELS, ARENA_H, ARENA_W), dtype=np.float32),
                "scalars": spaces.Box(low=-2.0, high=2.0, shape=(SCALAR_DIM,), dtype=np.float32),
                "card_mask": spaces.MultiBinary(5),
                "tile_mask": spaces.MultiBinary((5, NUM_TILES)),
            }
        )
        self.action_space = spaces.MultiDiscrete([5, NUM_TILES])

        self._next_uid = 1
        self.entities: list[SimEntity] = []
        self.towers: list[SimTower] = []
        self.pending_spells: list[PendingSpell] = []
        self.match_time = 0.0
        self.in_overtime = False

        self.player_elixir = 5.0
        self.enemy_elixir = 5.0
        self.player_hand: list[str] = []
        self.player_queue: list[str] = []
        self.enemy_hand: list[str] = []
        self.enemy_queue: list[str] = []
        self.enemy_cooldown = 0.0
        self.active_opp_policy = "balanced"

    def _init_deck(self, deck: list[str]) -> tuple[list[str], list[str]]:
        """Shuffle an 8-card deck and deal 4 starting hand cards plus 4-card queue."""
        shuffled = list(deck)
        self.rng.shuffle(shuffled)
        return shuffled[:4], shuffled[4:]

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        """Reset the match state and return the initial observation and info dict."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        self._next_uid = 1
        self.entities = []
        self.pending_spells = []
        self.match_time = 0.0
        self.in_overtime = False

        self.player_elixir = 5.0
        self.enemy_elixir = 5.0
        self.player_hand, self.player_queue = self._init_deck(self.player_deck_template)

        opp_deck_name = self.rng.choice(list(OPPONENT_DECK_POOL.keys()))
        self.enemy_hand, self.enemy_queue = self._init_deck(OPPONENT_DECK_POOL[opp_deck_name])
        self.enemy_cooldown = float(self.rng.uniform(0.8, 2.0))

        if self.opponent_mode == "curriculum":
            if self.opponent_model is not None and self.rng.random() < 0.35:
                self.active_opp_policy = "self_play"
            else:
                self.active_opp_policy = str(
                    self.rng.choice(["random", "bridge_spam", "heavy_push", "balanced"], p=[0.15, 0.25, 0.25, 0.35])
                )
        else:
            self.active_opp_policy = self.opponent_mode

        self.towers = [
            SimTower(
                team=0, kind="left", x=3.5, y=25.5,
                hp=PRINCESS_MAX_HP, max_hp=PRINCESS_MAX_HP,
                damage=109.0, hit_speed=0.8, range=7.5, active=True,
            ),
            SimTower(
                team=0, kind="right", x=14.5, y=25.5,
                hp=PRINCESS_MAX_HP, max_hp=PRINCESS_MAX_HP,
                damage=109.0, hit_speed=0.8, range=7.5, active=True,
            ),
            SimTower(
                team=0, kind="king", x=9.0, y=29.0,
                hp=KING_MAX_HP, max_hp=KING_MAX_HP,
                damage=109.0, hit_speed=1.0, range=7.0, active=False,
            ),
            SimTower(
                team=1, kind="left", x=3.5, y=6.5,
                hp=PRINCESS_MAX_HP, max_hp=PRINCESS_MAX_HP,
                damage=109.0, hit_speed=0.8, range=7.5, active=True,
            ),
            SimTower(
                team=1, kind="right", x=14.5, y=6.5,
                hp=PRINCESS_MAX_HP, max_hp=PRINCESS_MAX_HP,
                damage=109.0, hit_speed=0.8, range=7.5, active=True,
            ),
            SimTower(
                team=1, kind="king", x=9.0, y=2.5,
                hp=KING_MAX_HP, max_hp=KING_MAX_HP,
                damage=109.0, hit_speed=1.0, range=7.0, active=False,
            ),
        ]
        return self._get_obs(), {}

    def _tower_totals(self) -> tuple[float, float, int, int]:
        """Compute total remaining tower HP and crown counts for both teams."""
        p_hp = sum(t.hp for t in self.towers if t.team == 0)
        e_hp = sum(t.hp for t in self.towers if t.team == 1)
        p_crowns = sum(1 for t in self.towers if t.team == 1 and t.hp <= 0)
        e_crowns = sum(1 for t in self.towers if t.team == 0 and t.hp <= 0)
        return p_hp, e_hp, p_crowns, e_crowns

    def _spawn_card(self, team: int, card_name: str, x: float, y: float) -> bool:
        """Deduct elixir and spawn a spell or unit entities on the arena."""
        card = get_card(card_name)
        elixir = self.player_elixir if team == 0 else self.enemy_elixir
        if elixir + 1e-6 < card["elixir"]:
            return False

        if team == 0:
            self.player_elixir -= card["elixir"]
        else:
            self.enemy_elixir -= card["elixir"]

        if card["card_type"] == "spell":
            self.pending_spells.append(
                PendingSpell(
                    team=team,
                    name=card_name,
                    x=x,
                    y=y,
                    damage=card["total_damage"],
                    tower_damage=card["total_damage"] * card["tower_mult"],
                    radius=max(card["splash_radius"], 1.5),
                    targets=card["targets"],
                    stun_duration=card["stun_duration"],
                    timer=0.6,
                )
            )
            return True

        count = card["count"]
        if card_name == "Hog Rider":
            sight = 9.5
        elif card_name in ("Giant", "Royal Giant"):
            sight = 7.5
        elif card_name in ("Golem", "Lava Hound"):
            sight = 7.0
        else:
            sight = max(5.8, card["range"] + 1.5)

        for i in range(count):
            angle = (2.0 * math.pi * i) / max(count, 1)
            spread = 0.0 if count == 1 else (0.55 if count <= 5 else 0.9)
            ux = float(np.clip(x + math.cos(angle) * spread, 0.5, ARENA_W - 1.5))
            uy = float(np.clip(y + math.sin(angle) * spread, 0.5, ARENA_H - 1.5))
            self.entities.append(
                SimEntity(
                    uid=self._next_uid,
                    team=team,
                    name=card_name,
                    x=ux,
                    y=uy,
                    hp=max(card["hp_per_unit"], 1.0),
                    max_hp=max(card["hp_per_unit"], 1.0),
                    damage=card["damage_per_unit"],
                    hit_speed=max(card["hit_speed"], 0.4),
                    speed=card["speed"],
                    range=max(card["range"], 0.6),
                    is_flying=card["is_flying"],
                    targets=card["targets"],
                    splash_radius=card["splash_radius"],
                    stun_duration=card["stun_duration"],
                    is_building=card["card_type"] == "building",
                    lifetime=card["lifetime"],
                    is_kamikaze=card["is_kamikaze"],
                    sight_range=sight,
                    deploy_timer=1.0,
                    attack_cd=0.2,
                )
            )
            self._next_uid += 1
        return True

    def _play_hand_slot(self, team: int, slot: int, x: float, y: float) -> bool:
        """Play a card from the team's hand slot and rotate the card cycle."""
        hand = self.player_hand if team == 0 else self.enemy_hand
        queue = self.player_queue if team == 0 else self.enemy_queue
        if slot < 0 or slot >= len(hand):
            return False
        cname = hand[slot]
        if not self._spawn_card(team, cname, x, y):
            return False
        queue.append(cname)
        hand[slot] = queue.pop(0)
        return True

    def _step_opponent(self) -> None:
        """Advance enemy cooldown and execute one step of the active opponent policy."""
        self.enemy_cooldown -= SIM_TICK_DT
        if self.enemy_cooldown > 0:
            return

        if self.active_opp_policy == "noop":
            return

        if self.active_opp_policy == "self_play" and self.opponent_model is not None:
            import torch

            # Mirror board vertically & horizontally so enemy sees itself as bottom player
            unit_snaps = [
                UnitSnapshot(
                    team=1 - e.team,
                    x=(ARENA_W - 1.0) - e.x,
                    y=(ARENA_H - 1.0) - e.y,
                    hp=e.hp,
                    max_hp=e.max_hp,
                    is_flying=e.is_flying,
                    is_ranged_or_splash=(e.range > 2.0 or e.splash_radius > 0.0),
                    targets_buildings=(e.targets == "buildings"),
                    is_building=e.is_building,
                )
                for e in self.entities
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
                for t in self.towers
            ]
            total_dur = MATCH_DURATION + (OVERTIME_DURATION if self.in_overtime else 0.0)
            grid, scal, cm, tm = encode_observation(
                units=unit_snaps,
                towers=tower_snaps,
                player_elixir=self.enemy_elixir,
                time_remaining=max(0.0, total_dur - self.match_time),
                hand_cards=self.enemy_hand,
                is_double_elixir=(self.match_time >= 120.0 or self.in_overtime),
                is_overtime=self.in_overtime,
            )
            device = next(self.opponent_model.parameters()).device
            with torch.no_grad():
                out = self.opponent_model.forward_action_and_value(
                    torch.from_numpy(grid).unsqueeze(0).to(device),
                    torch.from_numpy(scal).unsqueeze(0).to(device),
                    torch.from_numpy(cm).unsqueeze(0).bool().to(device),
                    torch.from_numpy(tm).unsqueeze(0).bool().to(device),
                    deterministic=False,
                )
            c_act = int(out["card_action"][0])
            if c_act in (0, 1, 2, 3):
                t_act = int(out["tile_action"][0])
                mx, my = t_act % ARENA_W, t_act // ARENA_W
                real_x = float(np.clip((ARENA_W - 1.0) - float(mx) + 0.5, 0.5, ARENA_W - 1.5))
                real_y = float(np.clip((ARENA_H - 1.0) - float(my) + 0.5, 0.5, ARENA_H - 1.5))
                self._play_hand_slot(1, c_act, real_x, real_y)
            self.enemy_cooldown = AGENT_STEP_DT
            return

        affordable = [i for i, c in enumerate(self.enemy_hand) if get_card(c)["elixir"] <= self.enemy_elixir + 1e-6]
        if not affordable:
            return

        # Threat detection on enemy half (player troops pushing top)
        player_threats = [e for e in self.entities if e.team == 0 and e.y < 16.0]

        if self.active_opp_policy == "random":
            slot = int(self.rng.choice(affordable))
            card = get_card(self.enemy_hand[slot])
            tx = float(self.rng.uniform(1.0, ARENA_W - 2.0))
            max_y = ARENA_H - 2.0 if card["card_type"] == "spell" else 14.0
            min_y = 1.0 if card["card_type"] == "spell" else 3.0
            ty = float(self.rng.uniform(min_y, max_y))
            self._play_hand_slot(1, slot, tx, ty)
            self.enemy_cooldown = float(self.rng.uniform(1.2, 3.0))
            return

        if self.active_opp_policy == "bridge_spam":
            if self.enemy_elixir >= 4.0:
                slot = int(self.rng.choice(affordable))
                lane_x = 3.5 if self.rng.random() < 0.5 else 14.5
                card = get_card(self.enemy_hand[slot])
                ty = 25.0 if card["card_type"] == "spell" else 13.8
                self._play_hand_slot(1, slot, lane_x + float(self.rng.uniform(-0.8, 0.8)), ty)
                self.enemy_cooldown = float(self.rng.uniform(1.0, 2.0))
            return

        if self.active_opp_policy == "heavy_push":
            if player_threats and self.enemy_elixir >= 3.0:
                threat = max(player_threats, key=lambda u: u.hp)
                slot = int(self.rng.choice(affordable))
                card = get_card(self.enemy_hand[slot])
                ty = float(np.clip(threat.y, 3.0, 14.0)) if card["card_type"] != "spell" else threat.y
                self._play_hand_slot(1, slot, threat.x, ty)
                self.enemy_cooldown = 1.6
            elif self.enemy_elixir >= 8.0:
                tank_roles = ("tank", "win_con", "mini_tank")
                tanks = [i for i in affordable if get_card(self.enemy_hand[i])["role"] in tank_roles]
                slot = int(tanks[0]) if tanks else int(affordable[0])
                lane_x = 3.5 if self.rng.random() < 0.5 else 14.5
                self._play_hand_slot(1, slot, lane_x, 4.0)
                self.enemy_cooldown = 1.5
            return

        # "balanced": defends threats first, otherwise builds push from back or bridge
        if player_threats:
            threat = min(player_threats, key=lambda u: u.y)
            non_spells = [i for i in affordable if get_card(self.enemy_hand[i])["card_type"] != "spell"]
            slot = int(self.rng.choice(non_spells or affordable))
            card = get_card(self.enemy_hand[slot])
            ty = threat.y if card["card_type"] == "spell" else float(np.clip(threat.y - 2.0, 4.0, 14.0))
            tx = float(np.clip(threat.x + self.rng.uniform(-1.0, 1.0), 1.5, ARENA_W - 2.5))
            self._play_hand_slot(1, slot, tx, ty)
            self.enemy_cooldown = 1.6
        elif self.enemy_elixir >= 7.0:
            slot = int(self.rng.choice(affordable))
            card = get_card(self.enemy_hand[slot])
            lane_x = 3.5 if self.rng.random() < 0.5 else 14.5
            ty = 25.5 if card["card_type"] == "spell" else (4.5 if card["role"] == "tank" else 13.0)
            self._play_hand_slot(1, slot, lane_x, ty)
            self.enemy_cooldown = 1.8

    def _can_target(self, attacker_targets: str, target_is_flying: bool, target_is_building: bool) -> bool:
        """Return whether an attacker targeting rule permits hitting the target type."""
        if attacker_targets == "buildings":
            return target_is_building
        if attacker_targets == "ground":
            return not target_is_flying
        return True

    def _dist(self, x1: float, y1: float, x2: float, y2: float) -> float:
        """Compute Euclidean arena distance between two (x, y) coordinates."""
        return math.hypot(x2 - x1, y2 - y1)

    def _move_toward(self, e: SimEntity, tx: float, ty: float, dt: float) -> None:
        """Advance an entity toward (tx, ty), routing ground troops across bridges."""
        # Ground units must cross via bridges if target is across the river
        if not e.is_flying and e.speed > 0:
            crosses_river = (e.y > 16.5 and ty < 15.0) or (e.y < 14.5 and ty > 16.5)
            if crosses_river:
                bridge_x = 3.5 if abs(e.x - 3.5) <= abs(e.x - 14.5) else 14.5
                bridge_y = 15.5
                if abs(e.x - bridge_x) > 0.9:
                    tx, ty = bridge_x, bridge_y

        dx, dy = tx - e.x, ty - e.y
        d = math.hypot(dx, dy)
        if d > 1e-4:
            step = min(e.speed * dt, d)
            e.x = float(np.clip(e.x + (dx / d) * step, 0.5, ARENA_W - 1.5))
            e.y = float(np.clip(e.y + (dy / d) * step, 0.5, ARENA_H - 1.5))

    def _apply_damage_to_entity(self, target: SimEntity, dmg: float) -> None:
        """Subtract hit damage from a troop or building entity."""
        target.hp -= dmg

    def _apply_damage_to_tower(self, tower: SimTower, dmg: float) -> None:
        """Apply damage to a tower and activate King Tower on damage or tower loss."""
        tower.hp = max(0.0, tower.hp - dmg)
        if tower.kind == "king" and tower.hp > 0:
            tower.active = True
        elif tower.hp <= 0:
            # Losing a princess tower activates that team's king tower
            for t in self.towers:
                if t.team == tower.team and t.kind == "king":
                    t.active = True

    def _tick_physics(self, dt: float) -> tuple[float, float]:
        """Advance simulation by dt. Returns (player_spell_value, enemy_spell_value)."""
        regen_rate = (1.0 / 1.4) if (self.match_time >= 120.0 or self.in_overtime) else (1.0 / 2.8)
        self.player_elixir = min(MAX_ELIXIR, self.player_elixir + regen_rate * dt)
        self.enemy_elixir = min(MAX_ELIXIR, self.enemy_elixir + regen_rate * dt)
        self.match_time += dt

        # 1. Resolve spells
        p_spell_hits = 0.0
        remaining_spells: list[PendingSpell] = []
        for sp in self.pending_spells:
            sp.timer -= dt
            if sp.timer <= 0:
                hits = 0
                for ent in self.entities:
                    if ent.team != sp.team and ent.hp > 0:
                        if sp.targets == "ground" and ent.is_flying:
                            continue
                        if self._dist(sp.x, sp.y, ent.x, ent.y) <= sp.radius:
                            self._apply_damage_to_entity(ent, sp.damage)
                            if sp.stun_duration > 0:
                                ent.stun_timer = max(ent.stun_timer, sp.stun_duration)
                            hits += 1
                for tw in self.towers:
                    if tw.team != sp.team and tw.hp > 0:
                        if self._dist(sp.x, sp.y, tw.x, tw.y) <= sp.radius + 1.0:
                            self._apply_damage_to_tower(tw, sp.tower_damage)
                            hits += 1
                if sp.team == 0:
                    p_spell_hits += float(hits)
            else:
                remaining_spells.append(sp)
        self.pending_spells = remaining_spells

        # 2. Entities update (real Clash Royale deploy delay, sight-range aggro & target locking)
        entity_by_uid = {ent.uid: ent for ent in self.entities if ent.hp > 0}
        tower_by_key = {(t.team, t.kind): t for t in self.towers if t.hp > 0}

        for e in self.entities:
            if e.hp <= 0:
                continue
            if e.deploy_timer > 0:
                e.deploy_timer = max(0.0, e.deploy_timer - dt)
                continue
            if e.is_building and e.lifetime > 0:
                e.hp -= (e.max_hp / e.lifetime) * dt
                if e.hp <= 0:
                    continue
            if e.stun_timer > 0:
                e.stun_timer = max(0.0, e.stun_timer - dt)
                e.locked_uid = None
                e.locked_tower = None
                continue
            e.attack_cd = max(0.0, e.attack_cd - dt)

            # Validate existing entity lock
            locked_ent: SimEntity | None = None
            if e.locked_uid is not None:
                cand = entity_by_uid.get(e.locked_uid)
                if cand is not None and cand.hp > 0:
                    d_cand = self._dist(e.x, e.y, cand.x, cand.y)
                    max_chase = (e.range + 0.6) if e.is_building else (e.sight_range + 2.5)
                    if d_cand <= max_chase:
                        locked_ent = cand
                if locked_ent is None:
                    e.locked_uid = None

            # Validate existing tower lock
            locked_tw: SimTower | None = None
            if e.locked_tower is not None:
                cand_tw = tower_by_key.get((1 - e.team, e.locked_tower))
                if cand_tw is not None and cand_tw.hp > 0:
                    locked_tw = cand_tw
                else:
                    e.locked_tower = None

            # If not locked onto a tower swing or entity, scan sight_range for enemy units/buildings FIRST
            if locked_ent is None and locked_tw is None:
                best_ent: SimEntity | None = None
                best_ent_d = e.sight_range
                for other in self.entities:
                    if other.team == e.team or other.hp <= 0:
                        continue
                    if not self._can_target(e.targets, other.is_flying, other.is_building):
                        continue
                    d = self._dist(e.x, e.y, other.x, other.y)
                    if d <= best_ent_d:
                        best_ent = other
                        best_ent_d = d
                if best_ent is not None:
                    e.locked_uid = best_ent.uid
                    locked_ent = best_ent

            if locked_ent is not None:
                d_ent = self._dist(e.x, e.y, locked_ent.x, locked_ent.y)
                if d_ent <= e.range + 0.35:
                    if e.attack_cd <= 0:
                        if e.splash_radius > 0:
                            for oe in self.entities:
                                if (
                                    oe.team != e.team
                                    and oe.hp > 0
                                    and self._can_target(e.targets, oe.is_flying, oe.is_building)
                                ):
                                    if self._dist(locked_ent.x, locked_ent.y, oe.x, oe.y) <= e.splash_radius:
                                        self._apply_damage_to_entity(oe, e.damage)
                        else:
                            self._apply_damage_to_entity(locked_ent, e.damage)
                        e.attack_cd = e.hit_speed
                        if e.is_kamikaze:
                            e.hp = 0.0
                elif not e.is_building and e.speed > 0:
                    self._move_toward(e, locked_ent.x, locked_ent.y, dt)
            elif not e.is_building:
                best_tw = locked_tw
                if best_tw is None:
                    best_tw_d = 999.0
                    for tw in self.towers:
                        if tw.team != e.team and tw.hp > 0:
                            d = self._dist(e.x, e.y, tw.x, tw.y)
                            if d < best_tw_d:
                                best_tw = tw
                                best_tw_d = d
                if best_tw is not None:
                    d_tw = self._dist(e.x, e.y, best_tw.x, best_tw.y)
                    if d_tw <= e.range + 1.1:
                        e.locked_tower = best_tw.kind
                        if e.attack_cd <= 0:
                            self._apply_damage_to_tower(best_tw, e.damage)
                            e.attack_cd = e.hit_speed
                            if e.is_kamikaze:
                                e.hp = 0.0
                    else:
                        self._move_toward(e, best_tw.x, best_tw.y, dt)

        # 3. Towers attack closest enemy in range
        for tw in self.towers:
            if tw.hp <= 0 or not tw.active:
                continue
            tw.attack_cd = max(0.0, tw.attack_cd - dt)
            if tw.attack_cd > 0:
                continue
            target_e: SimEntity | None = None
            target_d = tw.range + 0.5
            for e in self.entities:
                if e.team != tw.team and e.hp > 0:
                    d = self._dist(tw.x, tw.y, e.x, e.y)
                    if d <= target_d:
                        target_d = d
                        target_e = e
            if target_e is not None:
                self._apply_damage_to_entity(target_e, tw.damage)
                tw.attack_cd = tw.hit_speed

        # 4. Cleanup dead entities
        self.entities = [e for e in self.entities if e.hp > 0]
        return p_spell_hits, 0.0

    def step(
        self, action: np.ndarray | tuple[int, int]
    ) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        """Execute one agent step, advance physics ticks, and return step outputs."""
        card_slot = int(action[0])
        tile_idx = int(action[1])
        tile_y = tile_idx // ARENA_W
        tile_x = tile_idx % ARENA_W

        p_hp_before, e_hp_before, p_crowns_before, e_crowns_before = self._tower_totals()
        enemy_ent_hp_before = sum(e.hp for e in self.entities if e.team == 1)
        player_ent_hp_before = sum(e.hp for e in self.entities if e.team == 0)

        played_spell = False
        invalid_penalty = 0.0
        played_card = False
        defensive_bonus = 0.0

        threats_on_half = [e for e in self.entities if e.team == 1 and e.hp > 0 and e.y >= 16.0]

        if card_slot in (0, 1, 2, 3):
            cname = self.player_hand[card_slot]
            card = get_card(cname)
            enemy_left_alive = any(t.team == 1 and t.kind == "left" and t.hp > 0 for t in self.towers)
            enemy_right_alive = any(t.team == 1 and t.kind == "right" and t.hp > 0 for t in self.towers)
            valid_troop = build_valid_troop_mask(enemy_left_alive, enemy_right_alive)

            is_legal_tile = (card["card_type"] == "spell") or bool(valid_troop[tile_y, tile_x])
            if is_legal_tile and self.player_elixir + 1e-6 >= card["elixir"]:
                dx_pos, dy_pos = float(tile_x) + 0.5, float(tile_y) + 0.5
                played_card = self._play_hand_slot(0, card_slot, dx_pos, dy_pos)
                played_spell = card["card_type"] == "spell"
                if played_card and not played_spell and threats_on_half:
                    nearest_d = min(self._dist(dx_pos, dy_pos, th.x, th.y) for th in threats_on_half)
                    if nearest_d <= 6.0:
                        defensive_bonus = 0.08
                    elif nearest_d > 9.5:
                        defensive_bonus = -0.08
            else:
                invalid_penalty = -0.05

        elixir_leak_penalty = -0.015 if (self.player_elixir >= 9.9 and not played_card) else 0.0

        # Run physics ticks for AGENT_STEP_DT
        total_spell_hits = 0.0
        n_ticks = max(1, int(round(AGENT_STEP_DT / SIM_TICK_DT)))
        for _ in range(n_ticks):
            self._step_opponent()
            s_hits, _ = self._tick_physics(SIM_TICK_DT)
            total_spell_hits += s_hits

        p_hp_after, e_hp_after, p_crowns_after, e_crowns_after = self._tower_totals()
        enemy_ent_hp_after = sum(e.hp for e in self.entities if e.team == 1)
        player_ent_hp_after = sum(e.hp for e in self.entities if e.team == 0)

        # Shaped reward
        reward = 0.0
        # 1. Tower damage delta
        reward += ((e_hp_before - e_hp_after) / 1000.0) * 1.2
        reward -= ((p_hp_before - p_hp_after) / 1000.0) * 1.2
        # 2. Crown bonuses
        reward += (p_crowns_after - p_crowns_before) * 2.0
        reward -= (e_crowns_after - e_crowns_before) * 2.0
        # 3. Troop combat trades (small dense signal)
        reward += np.clip((enemy_ent_hp_before - enemy_ent_hp_after) / 2000.0, -0.2, 0.25) * 0.25
        reward -= np.clip((player_ent_hp_before - player_ent_hp_after) / 2000.0, -0.2, 0.25) * 0.10
        # 4. Discourage wasted spells on empty tiles
        if played_spell and total_spell_hits == 0:
            reward -= 0.12
        elif played_spell and total_spell_hits >= 2:
            reward += 0.08
        reward += invalid_penalty + elixir_leak_penalty + defensive_bonus

        # Check termination
        p_king_alive = any(t.team == 0 and t.kind == "king" and t.hp > 0 for t in self.towers)
        e_king_alive = any(t.team == 1 and t.kind == "king" and t.hp > 0 for t in self.towers)

        terminated = False
        truncated = False
        winner = -2  # -2=in_progress, -1=draw, 0=player, 1=enemy

        if not e_king_alive:
            terminated = True
            winner = 0
            reward += 5.0
        elif not p_king_alive:
            terminated = True
            winner = 1
            reward -= 5.0
        elif self.in_overtime and p_crowns_after != e_crowns_after:
            terminated = True
            winner = 0 if p_crowns_after > e_crowns_after else 1
            reward += 4.0 if winner == 0 else -4.0
        elif self.match_time >= MATCH_DURATION and not self.in_overtime:
            if p_crowns_after != e_crowns_after:
                terminated = True
                winner = 0 if p_crowns_after > e_crowns_after else 1
                reward += 4.0 if winner == 0 else -4.0
            else:
                self.in_overtime = True
        elif self.match_time >= MATCH_DURATION + OVERTIME_DURATION:
            truncated = True
            if p_crowns_after != e_crowns_after:
                winner = 0 if p_crowns_after > e_crowns_after else 1
            elif e_hp_after != p_hp_after:
                winner = 0 if p_hp_after > e_hp_after else 1
            else:
                winner = -1
            if winner == 0:
                reward += 3.0
            elif winner == 1:
                reward -= 3.0

        info = {
            "winner": winner,
            "player_crowns": p_crowns_after,
            "enemy_crowns": e_crowns_after,
            "player_tower_hp": p_hp_after,
            "enemy_tower_hp": e_hp_after,
            "opponent_policy": self.active_opp_policy,
            "match_time": self.match_time,
        }
        return self._get_obs(), float(reward), terminated, truncated, info

    def _get_obs(self) -> dict[str, np.ndarray]:
        """Encode current arena entities, towers, elixir, and hand into tensors."""
        unit_snaps = [
            UnitSnapshot(
                team=e.team,
                x=e.x,
                y=e.y,
                hp=e.hp,
                max_hp=e.max_hp,
                is_flying=e.is_flying,
                is_ranged_or_splash=(e.range > 2.0 or e.splash_radius > 0.0),
                targets_buildings=(e.targets == "buildings"),
                is_building=e.is_building,
            )
            for e in self.entities
        ]
        tower_snaps = [
            TowerSnapshot(team=t.team, kind=t.kind, x=t.x, y=t.y, hp=t.hp, max_hp=t.max_hp)
            for t in self.towers
        ]
        total_dur = MATCH_DURATION + (OVERTIME_DURATION if self.in_overtime else 0.0)
        grid, scalars, card_mask, tile_mask = encode_observation(
            units=unit_snaps,
            towers=tower_snaps,
            player_elixir=self.player_elixir,
            time_remaining=max(0.0, total_dur - self.match_time),
            hand_cards=self.player_hand,
            is_double_elixir=(self.match_time >= 120.0 or self.in_overtime),
            is_overtime=self.in_overtime,
        )
        return {
            "grid": grid,
            "scalars": scalars,
            "card_mask": card_mask,
            "tile_mask": tile_mask,
        }
