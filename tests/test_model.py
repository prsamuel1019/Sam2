"""Tests for Phase 2: <10M param policy network, BC trainer, and PPO smoke run."""

import subprocess
import sys
import time
from pathlib import Path

import pytest
import torch

from src.env.state_encoder import ARENA_H, ARENA_W, GRID_CHANNELS, NUM_TILES, SCALAR_DIM
from src.model.policy_net import MAX_PARAM_BUDGET, ClashPolicyNet
from src.train.train_bc import generate_sim_demos, train_behavioral_cloning
from src.train.train_ppo import train_ppo


def test_policy_net_param_budget_and_latency(monkeypatch: pytest.MonkeyPatch) -> None:
    model = ClashPolicyNet()
    n_params = model.count_parameters()
    assert 100_000 < n_params < MAX_PARAM_BUDGET

    grid = torch.randn(1, GRID_CHANNELS, ARENA_H, ARENA_W)
    scalars = torch.randn(1, SCALAR_DIM)
    card_mask = torch.tensor([[True, False, True, False, True]])
    tile_mask = torch.ones((1, 5, NUM_TILES), dtype=torch.bool)
    tile_mask[:, :, :200] = False

    t0 = time.perf_counter()
    out = model.predict_with_heatmap(grid, scalars, card_mask, tile_mask, deterministic=True)
    dt_ms = (time.perf_counter() - t0) * 1000.0

    c_act = int(out["card_action"][0])
    assert card_mask[0, c_act]
    if c_act != 4:
        t_act = int(out["tile_action"][0])
        assert tile_mask[0, c_act, t_act]
    assert out["preview_heatmap"].shape == (ARENA_H, ARENA_W)
    assert dt_ms < 250.0  # comfortably real-time even on CPU

    monkeypatch.setattr("src.model.policy_net.MAX_PARAM_BUDGET", 100)
    with pytest.raises(ValueError, match="exceeds"):
        ClashPolicyNet()

    # Check survives python -O (assertions stripped)
    res_opt = subprocess.run(
        [
            sys.executable,
            "-O",
            "-c",
            (
                "import src.model.policy_net as p; p.MAX_PARAM_BUDGET = 100; "
                "p.ClashPolicyNet()"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_opt.returncode != 0 and "ValueError" in res_opt.stderr


def test_bc_and_ppo_smoke(tmp_path: Path) -> None:
    demo_path = tmp_path / "demos.npz"
    bc_ckpt = tmp_path / "bc_best.pt"
    generate_sim_demos(num_episodes=2, out_npz_path=demo_path, seed=11)
    train_behavioral_cloning(data_path=demo_path, out_ckpt=bc_ckpt, epochs=2, batch_size=32)
    assert bc_ckpt.exists()

    ppo_ckpt = train_ppo(
        total_timesteps=512,
        num_envs=2,
        num_steps=64,
        minibatch_size=64,
        update_epochs=2,
        init_ckpt=bc_ckpt,
        bc_data=demo_path,
        bc_coef=0.1,
        ckpt_dir=tmp_path / "ckpts",
        log_dir=tmp_path / "logs",
        seed=11,
    )
    assert ppo_ckpt.exists()
    assert (tmp_path / "logs" / "training_metrics.csv").exists()
    assert (tmp_path / "logs" / "training_curves.png").exists()


def test_eval_baselines_and_main(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from src.env.cr_sim import ClashRoyaleSimEnv
    from src.train import eval_baselines

    class FastEnv(ClashRoyaleSimEnv):
        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, **kwargs)
            self._fast_steps = 0

        def reset(self, *, seed: int | None = None, options: dict | None = None):
            self._fast_steps = 0
            return super().reset(seed=seed, options=options)

        def step(self, action):
            obs, rew, _term, _trunc, info = super().step(action)
            self._fast_steps += 1
            if self._fast_steps >= 2:
                info["winner"] = self._fast_steps % 2
                return obs, rew, True, False, info
            return obs, rew, False, False, info

    monkeypatch.setattr(eval_baselines, "ClashRoyaleSimEnv", FastEnv)

    res_rand = eval_baselines.evaluate_policy("Random", mode="random", episodes=2, seed=5)
    assert res_rand["episodes"] == 2

    res_scr = eval_baselines.evaluate_policy("Scripted", mode="scripted", episodes=2, seed=5)
    assert res_scr["episodes"] == 2

    with pytest.raises(ValueError, match="model must be provided"):
        eval_baselines.evaluate_policy("Broken", mode="unexpected", episodes=1)

    ckpt_dir = tmp_path / "ckpts"
    out_dir = tmp_path / "out"
    ckpt_dir.mkdir()
    torch.save({"model_state_dict": ClashPolicyNet().state_dict()}, ckpt_dir / "bc_best.pt")

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eval_baselines",
            "--episodes",
            "2",
            "--ckpt-dir",
            str(ckpt_dir),
            "--out-dir",
            str(out_dir),
        ],
    )
    eval_baselines.main()
    assert (out_dir / "baseline_eval.json").exists()
    assert (out_dir / "baseline_comparison.png").exists()
