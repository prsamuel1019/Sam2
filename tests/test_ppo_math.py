"""Mathematical unit tests for GAE, truncation bootstrapping, PPO updates, and action masking."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from src.env.state_encoder import ARENA_H, ARENA_W, GRID_CHANNELS, NUM_TILES, SCALAR_DIM
from src.model.policy_net import ClashPolicyNet, PolicyInputs
from src.train.ablation import run_ablation_suite, wilson_ci
from src.train.ppo_algo import (
    RolloutState,
    StepBatch,
    _bootstrap_truncated_rewards,
    compute_gae,
    flatten_rollout,
    ppo_update,
)
from src.train.ppo_config import PPOConfig, RolloutBuffer
from src.train.ppo_io import MetricsLogger, UpdateStats

if TYPE_CHECKING:
    from pathlib import Path


def test_compute_gae_hand_computed() -> None:
    """Verify GAE advantages and returns against hand-computed values."""
    device = torch.device("cpu")
    model = ClashPolicyNet().to(device)
    # Force value_head output to 0.0 for deterministic hand calculation of V(s_T).
    with torch.no_grad():
        for p in model.value_head.parameters():
            p.zero_()

    cfg = PPOConfig(gamma=0.9, gae_lambda=0.8)
    buf = RolloutBuffer.allocate(num_steps=2, num_envs=1, device=device)
    buf.reward[0, 0] = 1.0
    buf.reward[1, 0] = 2.0
    buf.value[0, 0] = 0.5
    buf.value[1, 0] = 0.25
    buf.done[0, 0] = 0.0
    buf.done[1, 0] = 0.0

    obs = {
        "grid": np.zeros((1, GRID_CHANNELS, ARENA_H, ARENA_W), dtype=np.float32),
        "scalars": np.zeros((1, SCALAR_DIM), dtype=np.float32),
    }
    state = RolloutState(
        obs=obs,
        next_done=torch.tensor([1.0], dtype=torch.float32),
        ep_returns=np.zeros(1, dtype=np.float32),
        recent_returns=[],
        recent_wins=[],
    )
    adv, ret = compute_gae(model, buf, state, cfg, device)
    # t=1 (terminal next_done=1): delta1 = 2.0 + 0 - 0.25 = 1.75; adv1 = 1.75
    # t=0 (next_nonterminal=1): delta0 = 1.0 + 0.9*0.25 - 0.5 = 0.725
    # adv0 = 0.725 + 0.9 * 0.8 * 1.75 = 1.985
    assert float(adv[1, 0]) == pytest.approx(1.75, abs=1e-5)
    assert float(adv[0, 0]) == pytest.approx(1.985, abs=1e-5)
    assert float(ret[0, 0]) == pytest.approx(1.985 + 0.5, abs=1e-5)


def test_bootstrap_truncated_rewards_and_resume_logger(tmp_path: Path) -> None:
    """Verify time-limit truncation adds gamma * V(final_obs) and MetricsLogger resume appends."""
    device = torch.device("cpu")
    model = ClashPolicyNet().to(device)
    with torch.no_grad():
        for p in model.value_head.parameters():
            p.zero_()
        model.value_head[-1].bias.fill_(2.0)

    rewards = np.array([1.0, 1.0], dtype=np.float64)
    terms = np.array([False, True])
    truncs = np.array([True, True])
    final_obs = [
        {
            "grid": np.zeros((GRID_CHANNELS, ARENA_H, ARENA_W), dtype=np.float32),
            "scalars": np.zeros(SCALAR_DIM, dtype=np.float32),
        },
        None,
    ]
    adj = _bootstrap_truncated_rewards(model, StepBatch(rewards, terms, truncs, final_obs), 0.9, device)
    assert adj[0] == pytest.approx(1.0 + 0.9 * 2.0, abs=1e-4)
    assert adj[1] == pytest.approx(1.0, abs=1e-4)

    logger = MetricsLogger(tmp_path, resume=False)
    logger.log_update(1, 128, UpdateStats(0.5, 0.5, 0.1, 0.2, 0.3, 100), 10)
    logger2 = MetricsLogger(tmp_path, resume=True)
    logger2.log_update(2, 256, UpdateStats(0.6, 0.6, 0.1, 0.2, 0.3, 110), 10)
    lines = (tmp_path / "training_metrics.csv").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 3


def test_ppo_update_with_bc_aux_and_rng() -> None:
    """Verify ppo_update runs cleanly with auxiliary BC loss and seeded Generator."""
    device = torch.device("cpu")
    model = ClashPolicyNet().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    cfg = PPOConfig(minibatch_size=2, update_epochs=1, bc_coef=0.1)
    buf = RolloutBuffer.allocate(num_steps=2, num_envs=2, device=device)
    buf.card_mask.fill_(True)
    buf.tile_mask.fill_(True)
    adv = torch.ones((2, 2), dtype=torch.float32)
    ret = torch.ones((2, 2), dtype=torch.float32)
    bc = (
        torch.zeros((4, GRID_CHANNELS, ARENA_H, ARENA_W)),
        torch.zeros((4, SCALAR_DIM)),
        torch.ones((4, 5), dtype=torch.bool),
        torch.ones((4, 5, NUM_TILES), dtype=torch.bool),
        torch.zeros(4, dtype=torch.long),
        torch.zeros(4, dtype=torch.long),
    )
    pg, vl, ent = ppo_update(model, opt, flatten_rollout(buf, adv, ret), bc, cfg)
    assert np.isfinite(pg)
    assert np.isfinite(vl)
    assert np.isfinite(ent)


@given(
    c0=st.booleans(),
    c1=st.booleans(),
    c2=st.booleans(),
    c3=st.booleans(),
    tile_idx=st.integers(min_value=0, max_value=NUM_TILES - 1),
)
@settings(max_examples=20, deadline=None)
def test_action_masking_invariant(c0: bool, c1: bool, c2: bool, c3: bool, tile_idx: int) -> None:
    """Sampled actions must always obey card_mask and tile_mask."""
    model = ClashPolicyNet()
    model.eval()
    grid = torch.zeros((1, GRID_CHANNELS, ARENA_H, ARENA_W))
    scal = torch.zeros((1, SCALAR_DIM))
    cmask = torch.tensor([[c0, c1, c2, c3, True]], dtype=torch.bool)
    tmask = torch.zeros((1, 5, NUM_TILES), dtype=torch.bool)
    tmask[0, :, tile_idx] = True
    tmask[0, 4, 0] = True
    with torch.no_grad():
        out = model.forward_action_and_value(PolicyInputs(grid, scal, cmask, tmask))
    ca = int(out["card_action"].item())
    ta = int(out["tile_action"].item())
    assert bool(cmask[0, ca].item()) is True
    assert bool(tmask[0, ca, ta].item()) is True


def test_wilson_ci_and_ablation_smoke(tmp_path: Path) -> None:
    """Verify Wilson confidence intervals and single-seed ablation suite."""
    assert wilson_ci(0, 0) == (0.0, 0.0)
    lo, hi = wilson_ci(15, 20)
    assert 0.5 < lo < 0.75 < hi < 1.0

    results = run_ablation_suite(seeds=(0,), episodes=1, timesteps=128, out_dir=tmp_path)
    assert len(results) == 2
    assert (tmp_path / "ablation_results.json").exists()
