"""Scripted tactical Clash Royale baseline agent (for benchmarking & optional demo gen)."""

from __future__ import annotations

import numpy as np

from src.env.cards import get_card
from src.env.cr_sim import ClashRoyaleSimEnv
from src.env.state_encoder import ARENA_W, build_valid_troop_mask


def scripted_tactical_action(env: ClashRoyaleSimEnv) -> tuple[int, int]:
    """
    Rule-based tactical baseline:
    - Casts AoE spell if 2+ enemy troops cluster together.
    - Pulls incoming enemy threats near center (x=8..9, y=20..22) with Valkyrie/Knight/MiniPEKKA.
    - Starts Giant push from behind King Tower when elixir >= 8.5, backs up with Musketeer/Archers.
    - Otherwise WAITs to build elixir.
    """
    hand = env.player_hand
    elixir = env.player_elixir
    affordable = [i for i, c in enumerate(hand) if get_card(c)["elixir"] <= elixir + 1e-6]
    if not affordable:
        return 4, 0

    enemy_left_alive = any(t.team == 1 and t.kind == "left" and t.hp > 0 for t in env.towers)
    enemy_right_alive = any(t.team == 1 and t.kind == "right" and t.hp > 0 for t in env.towers)
    valid_mask = build_valid_troop_mask(enemy_left_alive, enemy_right_alive)

    def _clamp_troop_tile(tx: float, ty: float) -> int:
        """Clamp target coordinates to the nearest legal troop drop tile index."""
        ix = int(np.clip(round(tx), 0, ARENA_W - 1))
        iy = int(np.clip(round(ty), 17, 31))
        if valid_mask[iy, ix]:
            return iy * ARENA_W + ix
        legal = np.argwhere(valid_mask)
        dists = np.abs(legal[:, 1] - ix) + np.abs(legal[:, 0] - iy)
        best = legal[int(np.argmin(dists))]
        return int(best[0] * ARENA_W + best[1])

    enemies = [e for e in env.entities if e.team == 1 and e.hp > 0]
    threats = [e for e in enemies if e.y >= 13.5]

    # 1. Spell value check on bunched enemies
    for slot in affordable:
        card = get_card(hand[slot])
        if card["card_type"] == "spell" and enemies:
            for e in enemies:
                nearby = sum(1 for o in enemies if np.hypot(o.x - e.x, o.y - e.y) <= max(card["splash_radius"], 2.0))
                if nearby >= 2 or (card["name"] == "Fireball" and e.hp >= 400 and e.y >= 16.0):
                    tx = int(np.clip(round(e.x), 0, ARENA_W - 1))
                    ty = int(np.clip(round(e.y), 0, 31))
                    return slot, ty * ARENA_W + tx

    # 2. Defend incoming threat with center pull or ranged support
    if threats:
        main_threat = max(threats, key=lambda u: u.hp)
        non_spells = [i for i in affordable if get_card(hand[i])["card_type"] != "spell"]
        if non_spells:
            # Prefer splash/mini-tank if threat is close, else ranged
            def _def_score(idx: int) -> float:
                """Score a hand card for defending against the highest-HP incoming threat."""
                c = get_card(hand[idx])
                if main_threat.is_flying and c["targets"] == "ground":
                    return -10.0
                if c["role"] in ("splash", "mini_tank"):
                    return 3.0
                if c["role"] == "ranged":
                    return 2.0
                return 0.5

            best_slot = max(non_spells, key=_def_score)
            if _def_score(best_slot) > 0:
                card = get_card(hand[best_slot])
                if card["role"] == "ranged":
                    pull_x = 3.5 if main_threat.x < 9.0 else 14.5
                    pull_y = max(main_threat.y + 4.5, 22.0)
                else:
                    # Center pull toward middle
                    pull_x = 8.5 if main_threat.x < 9.0 else 9.5
                    pull_y = max(main_threat.y + 2.0, 20.0)
                return best_slot, _clamp_troop_tile(pull_x, pull_y)

    # 3. Support existing tank
    friendly_tanks = [e for e in env.entities if e.team == 0 and e.max_hp >= 1500]
    if friendly_tanks:
        tank = friendly_tanks[0]
        support = [i for i in affordable if get_card(hand[i])["role"] in ("ranged", "splash")]
        if support:
            slot = support[0]
            return slot, _clamp_troop_tile(tank.x, max(tank.y + 2.0, 18.0))

    # 4. Build Giant push in back when high elixir
    if elixir >= 8.5:
        tanks = [i for i in affordable if get_card(hand[i])["role"] == "tank"]
        if tanks:
            lane_x = 3.5 if env.rng.random() < 0.5 else 14.5
            return tanks[0], _clamp_troop_tile(lane_x, 29.0)
        non_spells = [i for i in affordable if get_card(hand[i])["card_type"] != "spell"]
        if non_spells:
            lane_x = 3.5 if env.rng.random() < 0.5 else 14.5
            return non_spells[0], _clamp_troop_tile(lane_x, 26.0)

    return 4, 0
