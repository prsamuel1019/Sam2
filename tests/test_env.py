"""Tests for Phase 1: Card DB enrichment, canonical encoder, and Clash Royale simulator."""

import numpy as np

from src.env.cards import PLAYER_DEFAULT_DECK, card_feature_vector, get_card_db
from src.env.sim import ClashRoyaleSimEnv
from src.spec import ARENA_H, ARENA_W, GRID_CHANNELS, NUM_TILES, SCALAR_DIM


def test_card_db_populated_from_csv() -> None:
    db = get_card_db()
    assert len(db) >= 90
    for name in PLAYER_DEFAULT_DECK:
        assert name in db
        feat = card_feature_vector(name)
        assert feat.shape == (10,)
        assert np.all(np.isfinite(feat))


def test_sim_env_reset_and_step() -> None:
    env = ClashRoyaleSimEnv(opponent_mode="bridge_spam", seed=42)
    obs, _ = env.reset()
    assert obs["grid"].shape == (GRID_CHANNELS, ARENA_H, ARENA_W)
    assert obs["scalars"].shape == (SCALAR_DIM,)
    assert obs["card_mask"].shape == (5,)
    assert obs["tile_mask"].shape == (5, NUM_TILES)
    assert obs["card_mask"][4]  # WAIT is always valid

    # Step 200 times playing valid masked actions
    rng = np.random.default_rng(7)
    for _ in range(200):
        valid_cards = np.flatnonzero(obs["card_mask"])
        card_act = int(rng.choice(valid_cards))
        valid_tiles = np.flatnonzero(obs["tile_mask"][card_act])
        tile_act = int(rng.choice(valid_tiles))
        obs, reward, terminated, truncated, info = env.step((card_act, tile_act))
        assert np.isfinite(reward)
        if terminated or truncated:
            break
    assert "player_crowns" in info
    assert "enemy_crowns" in info


def test_center_pull_aggro_mechanic() -> None:
    env = ClashRoyaleSimEnv(opponent_mode="noop", seed=42)
    env.reset()
    # Spawn enemy Mini P.E.K.K.A at left lane (3.5, 20.0) and friendly Knight in center (7.5, 20.5)
    env.enemy_elixir = 10.0
    env.player_elixir = 10.0
    assert env._spawn_card(1, "Mini P.E.K.K.A", 3.5, 20.0)
    assert env._spawn_card(0, "Knight", 7.5, 20.5)
    # Advance past 1.0s deploy delay
    for _ in range(10):
        env._tick_physics(0.2)
    enemy = next(e for e in env.entities if e.team == 1)
    ally = next(e for e in env.entities if e.team == 0)
    # Enemy Mini P.E.K.K.A must aggro and walk right toward the center Knight (x > 4.0)
    assert enemy.locked_uid == ally.uid
    assert enemy.x > 4.0
