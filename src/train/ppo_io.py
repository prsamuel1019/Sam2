"""CSV metrics logging, training curve plotting, and checkpoint persistence."""

from __future__ import annotations

import csv
import logging
from dataclasses import dataclass

import matplotlib

matplotlib.use("Agg")
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import torch

if TYPE_CHECKING:
    from pathlib import Path

    from src.model.policy_net import ClashPolicyNet

logger = logging.getLogger(__name__)
MIN_WINRATE_EPISODES: int = 25


def _read_metrics_csv(csv_path: Path) -> tuple[list[int], list[float], list[float], list[float]]:
    """Parse update, reward, win_rate, and policy_loss columns from training CSV."""
    updates, rewards, win_rates, p_losses = [], [], [], []
    with csv_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            updates.append(int(row["update"]))
            rewards.append(float(row["mean_ep_reward"]))
            win_rates.append(float(row["win_rate"]))
            p_losses.append(float(row["policy_loss"]))
    return updates, rewards, win_rates, p_losses


def save_training_plot(csv_path: Path, plot_path: Path) -> None:
    """Render training progression curves from metrics CSV to a PNG chart."""
    updates, rewards, win_rates, p_losses = _read_metrics_csv(csv_path)
    if not updates:
        return

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    series = [
        (axes[0], win_rates, "#2563eb", "Win Rate Progression", "Win Rate", (0.0, 1.05)),
        (axes[1], rewards, "#16a34a", "Mean Episode Reward", "Reward", None),
        (axes[2], p_losses, "#dc2626", "Policy Loss", "Loss", None),
    ]
    for ax, vals, color, title, ylabel, ylim in series:
        ax.plot(updates, vals, color=color, linewidth=2)
        ax.set_title(title)
        ax.set_xlabel("PPO Update")
        ax.set_ylabel(ylabel)
        if ylim is not None:
            ax.set_ylim(*ylim)
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(plot_path, dpi=140)
    plt.close(fig)


@dataclass(frozen=True)
class UpdateStats:
    """Per-update scalar metrics logged to CSV and TensorBoard/plots."""

    mean_ret: float
    win_rate: float
    pg_loss: float
    v_loss: float
    ent_loss: float
    sps: int


@dataclass(frozen=True)
class TrainingProgress:
    """Checkpoint metadata describing current PPO training progress."""

    update: int
    global_step: int
    win_rate: float
    mean_ret: float
    num_wins: int


class MetricsLogger:
    """Handles CSV metric rows and periodic training curve exports."""

    def __init__(self, log_dir: Path, resume: bool = False) -> None:
        """Create log directory and initialize or append to the CSV header."""
        self.log_dir = log_dir
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.csv_path = self.log_dir / "training_metrics.csv"
        if not (resume and self.csv_path.exists()):
            with self.csv_path.open("w", encoding="utf-8", newline="") as f:
                csv.writer(f).writerow(
                    ["update", "timesteps", "mean_ep_reward", "win_rate", "policy_loss", "value_loss", "entropy", "sps"]
                )

    def log_update(
        self,
        update: int,
        global_step: int,
        stats: UpdateStats,
        num_updates: int,
    ) -> None:
        """Append one PPO update row and periodically refresh training curves."""
        with self.csv_path.open("a", encoding="utf-8", newline="") as f:
            csv.writer(f).writerow(
                [
                    update,
                    global_step,
                    f"{stats.mean_ret:.3f}",
                    f"{stats.win_rate:.3f}",
                    f"{stats.pg_loss:.4f}",
                    f"{stats.v_loss:.4f}",
                    f"{stats.ent_loss:.4f}",
                    stats.sps,
                ]
            )
        if update == 1 or update % max(1, num_updates // 10) == 0 or update == num_updates:
            logger.info(
                "[Update %03d/%d | steps=%s | SPS=%d] win_rate=%.2f mean_rew=%+.2f pg_loss=%.4f",
                update,
                num_updates,
                f"{global_step:,}",
                stats.sps,
                stats.win_rate,
                stats.mean_ret,
                stats.pg_loss,
            )
            save_training_plot(self.csv_path, self.log_dir / "training_curves.png")


class CheckpointManager:
    """Persists latest and best-winrate PPO model checkpoints."""

    def __init__(self, ckpt_dir: Path) -> None:
        """Initialize checkpoint directory and best win-rate tracker."""
        self.ckpt_dir = ckpt_dir
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.best_win_rate = -1.0

    def save(self, model: ClashPolicyNet, progress: TrainingProgress) -> None:
        """Save latest checkpoint and update best checkpoint when win rate improves."""
        payload = {
            "model_state_dict": model.state_dict(),
            "param_count": model.count_parameters(),
            "update": progress.update,
            "timesteps": progress.global_step,
            "win_rate": progress.win_rate,
            "mean_ep_reward": progress.mean_ret,
        }
        torch.save(payload, self.ckpt_dir / "ppo_latest.pt")
        if progress.win_rate >= self.best_win_rate and progress.num_wins >= MIN_WINRATE_EPISODES:
            self.best_win_rate = progress.win_rate
            torch.save(payload, self.ckpt_dir / "ppo_best.pt")
