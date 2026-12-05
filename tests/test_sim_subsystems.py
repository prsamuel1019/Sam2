"""Unit tests for decomposed simulator subsystems (elixir, spawning, spells, rewards, opponents)."""

from __future__ import annotations

import numpy as np
import pytest

from src.env.cards import get_card
from src.env.cr_sim import ClashRoyaleSimEnv
from src.env.sim import elixir, rewards, spawning, spells
from src.env.sim.entities import PendingSpell, SimEntity, build_initial_towers


def test_elixir_and_spawning_helpers() -> None:
    """Verify elixir regen rates, affordability, and deck rotation."""
    assert elixir.elixir_regen_rate(10.0, False) == pytest.approx(1.0 / 2.8)
    assert elixir.elixir_regen_rate(130.0, False) == pytest.approx(1.0 / 1.4)
    assert elixir.regenerate_elixir(9.9, 1.0, 1.0) == 10.0
    hand, queue = spawning.init_deck(["A", "B", "C", "D", "E", "F", "G", "H"], np.random.default_rng(1))
    assert len(hand) == 4 and len(queue) == 4
    assert spawning.cycle_hand_slot(hand, queue, 0) is True
    assert spawning.cycle_hand_slot(hand, queue, 9) is False


def test_spells_and_rewards_termination() -> None:
    """Verify pending spell detonation, overtime transitions, and tiebreaker winners."""
    towers = build_initial_towers()
    ent = SimEntity(
        1, 1, "Knight", 5.0, 5.0, 100.0, 100.0, 50.0, 1.0, 1.0, 1.0, False, "ground", 0.0, 0.0, False, 0.0, False
    )
    sp = PendingSpell(0, "Zap", 5.0, 5.0, 120.0, 40.0, 2.5, "air_and_ground", 0.5, 0.1)
    rem, hits = spells.resolve_pending_spells([sp], [ent], towers, 0.2)
    assert not rem and hits >= 1.0 and ent.hp < 0

    term, trunc, winner, _b, ot = rewards.check_termination(towers, (180.0, False), (0, 0), (1000.0, 1000.0))
    assert (term, trunc, winner, ot) == (False, False, -2, True)
    term2, trunc2, winner2, _b2, _ = rewards.check_termination(towers, (240.0, True), (0, 0), (2000.0, 1000.0))
    assert (term2, trunc2, winner2) == (False, True, 0)


def test_invalid_opponent_and_unknown_card() -> None:
    """Verify invalid opponent_mode and unknown card lookup raise explicit errors."""
    with pytest.raises(ValueError, match="Unknown opponent_mode"):
        ClashRoyaleSimEnv(opponent_mode="does_not_exist")
    with pytest.raises(KeyError, match="Unknown card"):
        get_card("Nonexistent Card Name")


def test_reward_helpers() -> None:
    """Unit-test defense_proximity_bonus, _tiebreak_winner, and _crown_winner_bonus."""
    ent = SimEntity(
        1, 1, "Knight", 5.0, 20.0, 100.0, 100.0, 50.0, 1.0, 1.0, 1.0, False, "ground", 0.0, 0.0, False, 0.0, False
    )
    assert rewards.defense_proximity_bonus([ent], 5.0, 20.5) > 0.0
    assert rewards.defense_proximity_bonus([ent], 5.0, 31.0) < 0.0
    assert rewards.defense_proximity_bonus([], 5.0, 20.5) == 0.0

    assert rewards._tiebreak_winner(0, 0, 1000.0, 1000.0) == -1
    assert rewards._tiebreak_winner(0, 0, 2000.0, 1000.0) == 0
    assert rewards._tiebreak_winner(0, 0, 1000.0, 2000.0) == 1
    assert rewards._tiebreak_winner(2, 1, 500.0, 1500.0) == 0
    assert rewards._tiebreak_winner(1, 2, 1500.0, 500.0) == 1

    assert rewards._crown_winner_bonus(2, 1, 4.0) == (0, 4.0)
    assert rewards._crown_winner_bonus(1, 2, 4.0) == (1, -4.0)
