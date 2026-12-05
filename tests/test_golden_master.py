"""Golden-master regression tests locking exact pre-refactor behavior."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from src.env.cr_sim import OPPONENT_MODES, ClashRoyaleSimEnv
from src.model.policy_net import ClashPolicyNet
from src.train.heuristics import scripted_tactical_action
from src.train.train_ppo import train_ppo

GOLDEN_DIR = Path(__file__).resolve().parent / "golden"


def _hash_obs(obs: dict[str, np.ndarray]) -> str:
    """Compute a deterministic SHA-256 hash over rounded observation arrays."""
    digest = hashlib.sha256()
    for key in ("grid", "scalars", "card_mask", "tile_mask"):
        arr = np.round(obs[key].astype(np.float64), 5) if obs[key].dtype.kind == "f" else obs[key]
        digest.update(arr.tobytes())
    return digest.hexdigest()


@pytest.mark.parametrize("mode", sorted(OPPONENT_MODES - {"self_play"}))
def test_golden_simulator_trace(mode: str) -> None:
    """Verify simulator trajectory, rewards, towers, and observation hashes match golden master."""
    expected = json.loads((GOLDEN_DIR / "sim_traces.json").read_text(encoding="utf-8"))[mode]
    env = ClashRoyaleSimEnv(opponent_mode=mode, seed=123)
    obs, _ = env.reset(seed=123)
    rng = np.random.default_rng(7)

    for step_idx, exp in enumerate(expected["steps"]):
        if step_idx % 2 == 0:
            valid_c = np.flatnonzero(obs["card_mask"])
            c_act = int(rng.choice(valid_c))
            valid_t = np.flatnonzero(obs["tile_mask"][c_act])
            t_act = int(rng.choice(valid_t))
        else:
            c_act, t_act = scripted_tactical_action(env)
        obs, rew, term, trunc, info = env.step((c_act, t_act))
        assert round(float(rew), 6) == exp["r"]
        assert (bool(term), bool(trunc)) == (exp["term"], exp["trunc"])
        assert round(float(env.player_elixir), 6) == exp["elx"]
        assert [round(float(t.hp), 4) for t in env.towers] == exp["towers"]
        assert (len(env.entities), int(info["winner"])) == (exp["ents"], exp["w"])
        assert [int(info["player_crowns"]), int(info["enemy_crowns"])] == exp["cr"]
        if step_idx % 25 == 0:
            assert _hash_obs(obs) == expected["obs_hashes"][str(step_idx)]
        if term or trunc:
            obs, _ = env.reset(seed=123 + step_idx)


def test_golden_self_play_trace() -> None:
    """Verify self-play rollout matches golden master within 1e-5."""
    expected = json.loads((GOLDEN_DIR / "self_play_trace.json").read_text(encoding="utf-8"))
    torch.manual_seed(0)
    opp_model = ClashPolicyNet().eval()
    env = ClashRoyaleSimEnv(opponent_mode="self_play", opponent_model=opp_model, seed=123)
    obs, _ = env.reset(seed=123)
    rng = np.random.default_rng(7)

    for step_idx, exp in enumerate(expected):
        valid_c = np.flatnonzero(obs["card_mask"])
        c_act = int(rng.choice(valid_c))
        valid_t = np.flatnonzero(obs["tile_mask"][c_act])
        t_act = int(rng.choice(valid_t))
        obs, rew, term, trunc, info = env.step((c_act, t_act))
        assert float(rew) == pytest.approx(exp["r"], abs=1e-5)
        assert float(env.player_elixir) == pytest.approx(exp["elx"], abs=1e-5)
        assert len(env.entities) == exp["ents"]
        assert int(info["winner"]) == exp["w"]
        if term or trunc:
            obs, _ = env.reset(seed=200 + step_idx)


def test_golden_encoder_snapshots() -> None:
    """Verify encode_observation hashes match golden snapshots across mid-game states."""
    expected = json.loads((GOLDEN_DIR / "encoder_snapshots.json").read_text(encoding="utf-8"))
    snap_by_step = {item["step"]: item["hash"] for item in expected}
    env = ClashRoyaleSimEnv(opponent_mode="balanced", seed=77)
    obs, _ = env.reset(seed=77)

    for step_idx in range(1, 101):
        obs, _, term, trunc, _ = env.step(scripted_tactical_action(env))
        if step_idx in snap_by_step:
            assert _hash_obs(obs) == snap_by_step[step_idx]
        if term or trunc:
            obs, _ = env.reset(seed=77 + step_idx)


def test_golden_ppo_first_update_cpu(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Verify first PPO update metrics on CPU match golden master within 1e-4."""
    expected = json.loads((GOLDEN_DIR / "ppo_smoke.json").read_text(encoding="utf-8"))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    from src.train.ppo_config import PPOConfig

    train_ppo(
        PPOConfig(
            total_timesteps=512,
            num_envs=2,
            num_steps=64,
            minibatch_size=64,
            update_epochs=2,
            ckpt_dir=tmp_path / "ckpts",
            log_dir=tmp_path / "logs",
            seed=0,
        )
    )
    rows = list(csv.DictReader((tmp_path / "logs" / "training_metrics.csv").open(encoding="utf-8")))
    for col in ("mean_ep_reward", "win_rate", "policy_loss", "value_loss", "entropy"):
        assert float(rows[0][col]) == pytest.approx(float(expected[col]), abs=1e-4)


def test_golden_heuristics_snapshot() -> None:
    """Verify scripted_tactical_action outputs match 200-step golden master sequence."""
    expected = json.loads((GOLDEN_DIR / "heuristics_snapshot.json").read_text(encoding="utf-8"))
    env = ClashRoyaleSimEnv(opponent_mode="bridge_spam", seed=55)
    env.reset(seed=55)

    for step_idx, exp_act in enumerate(expected):
        c_act, t_act = scripted_tactical_action(env)
        assert [int(c_act), int(t_act)] == exp_act
        _, _, term, trunc, _ = env.step((c_act, t_act))
        if term or trunc:
            env.reset(seed=55 + step_idx)
