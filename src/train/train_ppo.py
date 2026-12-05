"""From-scratch PPO trainer with optional BC warm-start & auxiliary imitation loss."""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np
import numpy.typing as npt
import torch

from src.train.ppo_algo import RolloutState, collect_rollout, compute_gae, flatten_rollout, ppo_update
from src.train.ppo_config import ADAM_EPS, PPOConfig, RolloutBuffer, build_envs, init_model, load_bc_tensors, make_env
from src.train.ppo_io import (
    CheckpointManager,
    MetricsLogger,
    TrainingProgress,
    UpdateStats,
    save_training_plot,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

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

    num_updates = max(1, config.total_timesteps // (config.num_envs * config.num_steps))
    buf = RolloutBuffer.allocate(config.num_steps, config.num_envs, device)
    obs_raw = cast("dict[str, npt.NDArray[np.float32]]", envs.reset(seed=config.seed)[0])
    obs_init: dict[str, npt.NDArray[np.float32]] = {str(k): np.asarray(v, dtype=np.float32) for k, v in obs_raw.items()}
    state = RolloutState(
        obs=obs_init,
        next_done=torch.zeros(config.num_envs, dtype=torch.float32, device=device),
        ep_returns=np.zeros(config.num_envs, dtype=np.float32),
        recent_returns=[],
        recent_wins=[],
    )
    start_time = time.time()

    for update in range(1, num_updates + 1):
        collect_rollout(envs, model, buf, state, config)
        advantages, returns = compute_gae(model, buf, state, config, device)
        pg_l, v_l, ent_l = ppo_update(model, optimizer, flatten_rollout(buf, advantages, returns), bc_tensors, config)

        mean_ret = float(np.mean(state.recent_returns[-RECENT_WINDOW:])) if state.recent_returns else 0.0
        win_rate = float(np.mean(state.recent_wins[-RECENT_WINDOW:])) if state.recent_wins else 0.0
        sps = int(state.global_step / max(time.time() - start_time, 1e-3))
        stats = UpdateStats(mean_ret, win_rate, pg_l, v_l, ent_l, sps)
        metrics.log_update(update, state.global_step, stats, num_updates)
        progress = TrainingProgress(update, state.global_step, win_rate, mean_ret, len(state.recent_wins))
        ckpts.save(model, progress)

    envs.close()
    save_training_plot(metrics.csv_path, config.log_dir / "training_curves.png")
    return config.ckpt_dir / "ppo_latest.pt"


def train_ppo(config: PPOConfig | None = None) -> Path:
    """Public PPO training entry point accepting a typed PPOConfig."""
    return run_ppo(config or PPOConfig())


def build_parser() -> argparse.ArgumentParser:
    """Build argument parser for PPO CLI with PPOConfig defaults."""
    defaults = PPOConfig()
    parser = argparse.ArgumentParser(description="Train from-scratch Clash Royale PPO agent")
    parser.add_argument("--timesteps", type=int, default=defaults.total_timesteps)
    parser.add_argument("--num-envs", type=int, default=defaults.num_envs)
    parser.add_argument("--num-steps", type=int, default=defaults.num_steps)
    parser.add_argument("--lr", type=float, default=defaults.lr)
    parser.add_argument("--opponent-mode", type=str, default=defaults.opponent_mode)
    parser.add_argument("--init-ckpt", type=Path, default=defaults.init_ckpt)
    parser.add_argument("--bc-data", type=Path, default=defaults.bc_data)
    parser.add_argument("--bc-coef", type=float, default=defaults.bc_coef)
    parser.add_argument("--ckpt-dir", type=Path, default=defaults.ckpt_dir)
    parser.add_argument("--log-dir", type=Path, default=defaults.log_dir)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for PPO reinforcement learning training."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = build_parser().parse_args(list(argv) if argv is not None else None)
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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
