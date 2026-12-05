"""Unit tests for BC JSONL import, PPO CheckpointManager, and eval_baselines."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch

from src.env.cards import PLAYER_DEFAULT_DECK
from src.env.cr_sim import ClashRoyaleSimEnv
from src.model.policy_net import ClashPolicyNet
from src.train import eval_baselines
from src.train.bc_data import import_jsonl_demos, load_demo_dataset
from src.train.ppo_io import CheckpointManager, save_training_plot
from src.train.train_ppo import train_ppo


def test_jsonl_demo_import_and_empty_error(tmp_path: Path) -> None:
    """Verify JSONL match records convert to .npz tensors and empty logs raise ValueError."""
    rec = {
        "units": [{"team": 0, "x": 5.0, "y": 20.0, "hp": 500.0, "max_hp": 500.0}],
        "towers": [{"team": 0, "kind": "king", "x": 9.0, "y": 29.0, "hp": 4824.0, "max_hp": 4824.0}],
        "player_elixir": 6.0,
        "hand_cards": PLAYER_DEFAULT_DECK[:4],
        "card_action": 4,
        "tile_x": 0,
        "tile_y": 0,
    }
    jsonl = tmp_path / "demos.jsonl"
    jsonl.write_text(json.dumps(rec) + "\n", encoding="utf-8")
    ds = load_demo_dataset(jsonl)
    assert len(ds) == 1

    empty_jsonl = tmp_path / "empty.jsonl"
    empty_jsonl.write_text("\n", encoding="utf-8")
    with pytest.raises(ValueError, match="No valid training samples"):
        import_jsonl_demos(empty_jsonl, tmp_path / "out.npz")


def test_checkpoint_manager_and_unknown_ppo_kwarg(tmp_path: Path) -> None:
    """Verify CheckpointManager writes ppo_best.pt and train_ppo rejects unknown kwargs."""
    mgr = CheckpointManager(tmp_path)
    mgr.save(ClashPolicyNet(), 1, 128, 0.8, 1.0, num_wins=25)
    assert (tmp_path / "ppo_best.pt").exists()
    csv_p = tmp_path / "empty.csv"
    csv_p.write_text("update,mean_ep_reward,win_rate,policy_loss\n", encoding="utf-8")
    save_training_plot(csv_p, tmp_path / "plot.png")
    assert not (tmp_path / "plot.png").exists()
    with pytest.raises(TypeError, match="Unexpected keyword"):
        train_ppo(not_a_real_arg=1)


def test_eval_baselines_and_main(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Verify eval_baselines random/scripted/model paths and CLI output artifacts."""

    class FastEnv(ClashRoyaleSimEnv):
        def __init__(self, *args: object, **kwargs: object) -> None:
            super().__init__(*args, **kwargs)  # type: ignore[arg-type]
            self._n = 0

        def step(self, action):  # type: ignore[no-untyped-def]
            obs, rew, _t, _tr, info = super().step(action)
            self._n += 1
            if self._n >= 2:
                return obs, rew, True, False, {**info, "winner": self._n % 2}
            return obs, rew, False, False, info

    monkeypatch.setattr(eval_baselines, "ClashRoyaleSimEnv", FastEnv)
    assert eval_baselines.evaluate_policy("Random", mode="random", episodes=2)["episodes"] == 2
    assert eval_baselines.evaluate_policy("Scripted", mode="scripted", episodes=2)["episodes"] == 2
    ckpt_dir, out_dir = tmp_path / "c", tmp_path / "o"
    ckpt_dir.mkdir()
    torch.save({"model_state_dict": ClashPolicyNet().state_dict()}, ckpt_dir / "bc_best.pt")
    monkeypatch.setattr(
        sys, "argv", ["eval", "--episodes", "2", "--ckpt-dir", str(ckpt_dir), "--out-dir", str(out_dir)]
    )
    eval_baselines.main()
    assert (out_dir / "baseline_eval.json").exists() and (out_dir / "baseline_comparison.png").exists()
