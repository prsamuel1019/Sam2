"""Multi-seed ablation runner with 95% Wilson confidence intervals."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING

from src.config import CKPT_DIR, LOGS_DIR
from src.train.eval_baselines import EvalConfig, evaluate_policy
from src.train.train_ppo import PPOConfig, run_ppo

if TYPE_CHECKING:
    from pathlib import Path


@dataclass(frozen=True)
class AblationResult:
    """Summary statistics and 95% Wilson CI for one ablation configuration."""

    name: str
    seeds: int
    episodes_per_seed: int
    mean_win_rate: float
    ci_low: float
    ci_high: float
    mean_reward: float


def wilson_ci(wins: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """Compute the 95% Wilson score confidence interval for a binomial proportion."""
    if total <= 0:
        return 0.0, 0.0
    p = wins / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    margin = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return max(0.0, center - margin), min(1.0, center + margin)


def run_ablation_suite(
    seeds: tuple[int, ...] = (0, 1, 2),
    episodes: int = 20,
    timesteps: int = 2048,
    out_dir: Path = LOGS_DIR,
) -> list[AblationResult]:
    """Compare scratch PPO vs BC-warmstart PPO across seeds with 95% Wilson CIs."""
    configs: list[tuple[str, Path | None]] = [
        ("ppo_scratch", None),
        ("bc_to_ppo", CKPT_DIR / "bc_best.pt" if (CKPT_DIR / "bc_best.pt").exists() else None),
    ]
    results: list[AblationResult] = []
    for name, init_ckpt in configs:
        total_wins = 0
        total_eps = 0
        rewards: list[float] = []
        for seed in seeds:
            run_dir = out_dir / "ablation" / f"{name}_s{seed}"
            ckpt = run_ppo(
                PPOConfig(
                    total_timesteps=timesteps,
                    num_envs=2,
                    num_steps=64,
                    minibatch_size=64,
                    update_epochs=2,
                    init_ckpt=init_ckpt,
                    ckpt_dir=run_dir / "ckpts",
                    log_dir=run_dir / "logs",
                    seed=seed,
                )
            )
            stats = evaluate_policy(str(ckpt), EvalConfig(episodes=episodes, seed=seed))
            wr = float(stats["win_rate"])
            total_wins += round(wr * episodes)
            total_eps += episodes
            rewards.append(float(stats["mean_reward"]))
        ci_lo, ci_hi = wilson_ci(total_wins, total_eps)
        results.append(
            AblationResult(
                name=name,
                seeds=len(seeds),
                episodes_per_seed=episodes,
                mean_win_rate=round(total_wins / max(total_eps, 1), 4),
                ci_low=round(ci_lo, 4),
                ci_high=round(ci_hi, 4),
                mean_reward=round(sum(rewards) / max(len(rewards), 1), 3),
            )
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "ablation_results.json").write_text(
        json.dumps([asdict(r) for r in results], indent=2),
        encoding="utf-8",
    )
    return results
