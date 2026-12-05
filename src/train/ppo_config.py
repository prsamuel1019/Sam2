"""Configuration, environment factory, and model initialization for PPO."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import gymnasium as gym
import torch

from src.dashboard.model_loader import verify_checkpoint_sha256
from src.env.sim import ClashRoyaleSimEnv
from src.model.policy_net import ClashPolicyNet
from src.spec import ARENA_H, ARENA_W, GRID_CHANNELS, NUM_CARD_ACTIONS, NUM_TILES, SCALAR_DIM
from src.train.train_bc import load_demo_dataset

if TYPE_CHECKING:
    from collections.abc import Callable

ADAM_EPS: float = 1e-5


@dataclass(frozen=True)
class PPOConfig:
    """Hyper-parameters and output paths for PPO training."""

    total_timesteps: int = 200_000
    num_envs: int = 8
    num_steps: int = 128
    lr: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    ent_coef: float = 0.02
    vf_coef: float = 0.5
    update_epochs: int = 4
    minibatch_size: int = 256
    opponent_mode: str = "curriculum"
    init_ckpt: Path | None = None
    bc_data: Path | None = None
    bc_coef: float = 0.0
    ckpt_dir: Path = Path("checkpoints")
    log_dir: Path = Path("logs")
    seed: int = 42
    resume: bool = False


@dataclass
class RolloutBuffer:
    """Pre-allocated rollout tensors for vectorized PPO collection."""

    grid: torch.Tensor
    scalars: torch.Tensor
    card_mask: torch.Tensor
    tile_mask: torch.Tensor
    card_action: torch.Tensor
    tile_action: torch.Tensor
    log_prob: torch.Tensor
    reward: torch.Tensor
    done: torch.Tensor
    value: torch.Tensor

    @classmethod
    def allocate(cls, num_steps: int, num_envs: int, device: torch.device) -> RolloutBuffer:
        """Allocate zeroed rollout tensors on target device."""
        return cls(
            grid=torch.zeros(
                (num_steps, num_envs, GRID_CHANNELS, ARENA_H, ARENA_W), dtype=torch.float32, device=device
            ),
            scalars=torch.zeros((num_steps, num_envs, SCALAR_DIM), dtype=torch.float32, device=device),
            card_mask=torch.zeros((num_steps, num_envs, NUM_CARD_ACTIONS), dtype=torch.bool, device=device),
            tile_mask=torch.zeros((num_steps, num_envs, NUM_CARD_ACTIONS, NUM_TILES), dtype=torch.bool, device=device),
            card_action=torch.zeros((num_steps, num_envs), dtype=torch.long, device=device),
            tile_action=torch.zeros((num_steps, num_envs), dtype=torch.long, device=device),
            log_prob=torch.zeros((num_steps, num_envs), dtype=torch.float32, device=device),
            reward=torch.zeros((num_steps, num_envs), dtype=torch.float32, device=device),
            done=torch.zeros((num_steps, num_envs), dtype=torch.float32, device=device),
            value=torch.zeros((num_steps, num_envs), dtype=torch.float32, device=device),
        )


def make_env(opponent_mode: str, seed: int) -> Callable[[], ClashRoyaleSimEnv]:
    """Create a deferred factory returning a seeded ClashRoyaleSimEnv instance."""

    def _thunk() -> ClashRoyaleSimEnv:
        """Instantiate a seeded simulator environment for SyncVectorEnv."""
        return ClashRoyaleSimEnv(opponent_mode=opponent_mode, seed=seed)

    return _thunk


def build_envs(config: PPOConfig) -> gym.vector.SyncVectorEnv:
    """Create vectorized ClashRoyaleSimEnv instances."""
    return gym.vector.SyncVectorEnv([make_env(config.opponent_mode, config.seed + i) for i in range(config.num_envs)])


def init_model(config: PPOConfig, device: torch.device) -> ClashPolicyNet:
    """Initialize ClashPolicyNet from blank weights, save epoch-1 baseline, and optionally warm-start."""
    model = ClashPolicyNet().to(device)
    config.ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"model_state_dict": model.state_dict(), "param_count": model.count_parameters(), "update": 0},
        config.ckpt_dir / "ppo_epoch_001.pt",
    )
    if config.init_ckpt is not None and config.init_ckpt.exists():
        verify_checkpoint_sha256(config.init_ckpt)
        ckpt = torch.load(config.init_ckpt, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"])
    return model


def load_bc_tensors(config: PPOConfig) -> tuple[torch.Tensor, ...] | None:
    """Load optional behavioral cloning dataset tensors for auxiliary regularization."""
    if config.bc_data is None or not config.bc_data.exists() or config.bc_coef <= 0:
        return None
    return load_demo_dataset(config.bc_data).tensors
