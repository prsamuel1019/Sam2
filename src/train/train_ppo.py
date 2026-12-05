"""From-scratch PPO trainer with optional BC warm-start & auxiliary imitation loss."""

from __future__ import annotations

import argparse
import logging
import time
from dataclasses import fields
from pathlib import Path
from typing import Any  # gymnasium SyncVectorEnv reset output boundary

import numpy as np
import torch

from src.train.ppo_algo import RolloutState, collect_rollout, compute_gae, flatten_rollout, ppo_update
from src.train.ppo_config import ADAM_EPS, PPOConfig, RolloutBuffer, build_envs, init_model, load_bc_tensors, make_env
from src.train.ppo_io import CheckpointManager, MetricsLogger, save_training_plot

logger = logging.getLogger(__name__)
RECENT_WINDOW: int = 40

__all__ = ["PPOConfig", "make_env", "run_ppo", "save_training_plot", "train_ppo"]


def run_ppo(config: PPOConfig) -> Path:
    """Train ClashPolicyNet using vectorized PPO with optional BC regularization."""
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    envs = build_envs(config)
    model = init_model(config, device)
    logger.info("Initialized ClashPolicyNet: %s params on %s", f"{model.count_parameters():,}", device)

    bc_tensors = load_bc_tensors(config)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr, eps=ADAM_EPS)
    metrics = MetricsLogger(config.log_dir, resume=config.resume)
    ckpts = CheckpointManager(config.ckpt_dir)
    rng = np.random.default_rng(config.seed)

    num_updates = max(1, config.total_timesteps // (config.num_envs * config.num_steps))
    buf = RolloutBuffer.allocate(config.num_steps, config.num_envs, device)
    obs_init: Any
    obs_init, _ = envs.reset(seed=config.seed)
    state = RolloutState(
        obs=obs_init,
        next_done=torch.zeros(config.num_envs, dtype=torch.float32, device=device),
        ep_returns=np.zeros(config.num_envs, dtype=np.float32),
        recent_returns=[],
        recent_wins=[],
    )
    start_time = time.time()

    for update in range(1, num_updates + 1):
        collect_rollout(envs, model, buf, state, device, gamma=config.gamma)
        advantages, returns = compute_gae(model, buf, state, config, device)
        pg_l, v_l, ent_l = ppo_update(
            model, optimizer, flatten_rollout(buf, advantages, returns), bc_tensors, config, rng=rng
        )

        mean_ret = float(np.mean(state.recent_returns[-RECENT_WINDOW:])) if state.recent_returns else 0.0
        win_rate = float(np.mean(state.recent_wins[-RECENT_WINDOW:])) if state.recent_wins else 0.0
        sps = int(state.global_step / max(time.time() - start_time, 1e-3))
        metrics.log_update(update, state.global_step, (mean_ret, win_rate, pg_l, v_l, ent_l, sps), num_updates)
        ckpts.save(model, update, state.global_step, win_rate, mean_ret, len(state.recent_wins))

    envs.close()
    save_training_plot(metrics.csv_path, config.log_dir / "training_curves.png")
    return config.ckpt_dir / "ppo_latest.pt"


def train_ppo(config: PPOConfig | None = None, **kwargs: Any) -> Path:
    """Backward-compatible entry point accepting PPOConfig or keyword hyperparameters."""
    if config is not None:
        return run_ppo(config)
    valid_keys = {f.name for f in fields(PPOConfig)}
    unknown = set(kwargs) - valid_keys
    if unknown:
        raise TypeError(f"Unexpected keyword arguments for train_ppo: {sorted(unknown)}")
    return run_ppo(PPOConfig(**kwargs))


def main() -> None:  # pragma: no cover
    """CLI entry point for PPO reinforcement learning training."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description="Train from-scratch Clash Royale PPO agent")
    parser.add_argument("--timesteps", type=int, default=200_000)
    parser.add_argument("--num-envs", type=int, default=8)
    parser.add_argument("--num-steps", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--opponent-mode", type=str, default="curriculum")
    parser.add_argument("--init-ckpt", type=Path, default=None)
    parser.add_argument("--bc-data", type=Path, default=None)
    parser.add_argument("--bc-coef", type=float, default=0.0)
    parser.add_argument("--ckpt-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--log-dir", type=Path, default=Path("logs"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run_ppo(
        PPOConfig(
            total_timesteps=args.timesteps,
            num_envs=args.num_envs,
            num_steps=args.num_steps,
            lr=args.lr,
            opponent_mode=args.opponent_mode,
            init_ckpt=args.init_ckpt,
            bc_data=args.bc_data,
            bc_coef=args.bc_coef,
            ckpt_dir=args.ckpt_dir,
            log_dir=args.log_dir,
            seed=args.seed,
        )
    )


if __name__ == "__main__":  # pragma: no cover
    main()
