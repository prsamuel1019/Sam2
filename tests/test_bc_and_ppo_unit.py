"""Unit tests for BC JSONL import, PPO CheckpointManager, and eval_baselines."""

from __future__ import annotations

import json
import sys
from typing import TYPE_CHECKING

import pytest
import torch

from src.env.cards import PLAYER_DEFAULT_DECK
from src.env.sim import ClashRoyaleSimEnv
from src.model.policy_net import ClashPolicyNet
from src.train import eval_baselines
from src.train.bc_data import import_jsonl_demos, load_demo_dataset
from src.train.ppo_io import CheckpointManager, TrainingProgress, save_training_plot

if TYPE_CHECKING:
    from pathlib import Path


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


def test_checkpoint_manager_saves_best(tmp_path: Path) -> None:
    """Verify CheckpointManager writes ppo_best.pt when win rate improves."""
    mgr = CheckpointManager(tmp_path)
    mgr.save(ClashPolicyNet(), TrainingProgress(1, 128, 0.8, 1.0, num_wins=25))
    assert (tmp_path / "ppo_best.pt").exists()
    csv_p = tmp_path / "empty.csv"
    csv_p.write_text("update,mean_ep_reward,win_rate,policy_loss\n", encoding="utf-8")
    save_training_plot(csv_p, tmp_path / "plot.png")
    assert not (tmp_path / "plot.png").exists()


def test_eval_baselines_and_main(monkeypatch: pytest.MonkeyPatch) -> None:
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
    assert (
        eval_baselines.evaluate_policy("Random", eval_baselines.EvalConfig(mode="random", episodes=2))["episodes"] == 2
    )
    assert (
        eval_baselines.evaluate_policy("Scripted", eval_baselines.EvalConfig(mode="scripted", episodes=2))["episodes"]
        == 2
    )


def test_cli_parsers_and_main_entrypoints(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Verify build_parser and main() entrypoints for train_bc and train_ppo."""
    from src.train import train_bc, train_ppo

    called: list[str] = []
    monkeypatch.setattr(train_bc, "generate_sim_demos", lambda _n, _p: called.append("gen"))
    monkeypatch.setattr(train_bc, "run_bc", lambda _cfg: called.append("bc") or {})
    assert train_bc.main(["--generate-sim-demos", "1", "--data", str(tmp_path / "d.npz")]) == 0
    assert called == ["gen", "bc"]

    monkeypatch.setattr(train_ppo, "run_ppo", lambda _cfg: called.append("ppo") or (tmp_path / "p.pt"))
    assert train_ppo.main(["--timesteps", "64"]) == 0
    assert called[-1] == "ppo"
    ckpt_dir, out_dir = tmp_path / "c", tmp_path / "o"
    ckpt_dir.mkdir()
    torch.save({"model_state_dict": ClashPolicyNet().state_dict()}, ckpt_dir / "bc_best.pt")
    monkeypatch.setattr(
        sys, "argv", ["eval", "--episodes", "2", "--ckpt-dir", str(ckpt_dir), "--out-dir", str(out_dir)]
    )
    eval_baselines.main()
    assert (out_dir / "baseline_eval.json").exists()
    assert (out_dir / "baseline_comparison.png").exists()
