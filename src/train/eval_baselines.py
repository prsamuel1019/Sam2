"""Evaluate and compare Random, Scripted, Epoch-1, BC, and Final PPO checkpoints."""

from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.dashboard.model_loader import verify_checkpoint_sha256
from src.env.cr_sim import ClashRoyaleSimEnv, Observation
from src.model.policy_net import ClashPolicyNet, PolicyInputs
from src.train.heuristics import scripted_tactical_action

logger = logging.getLogger(__name__)
BAR_PALETTE: tuple[str, ...] = ("#94a3b8", "#f59e0b", "#ef4444", "#3b82f6", "#16a34a", "#059669")


@dataclass
class EpisodeOutcome:
    """Single match evaluation summary."""

    winner: int
    total_reward: float
    player_crowns: int
    enemy_crowns: int
    latencies_ms: list[float]


def _select_action(
    env: ClashRoyaleSimEnv,
    obs: Observation,
    mode: str,
    model: ClashPolicyNet | None,
    device: torch.device,
) -> tuple[int, int, float | None]:
    """Select an action for random, scripted, or model evaluation mode."""
    if mode == "random":
        valid_c = np.flatnonzero(obs["card_mask"])
        c_act = int(env.rng.choice(valid_c))
        valid_t = np.flatnonzero(obs["tile_mask"][c_act])
        return c_act, int(env.rng.choice(valid_t)), None
    if mode == "scripted":
        c_act, t_act = scripted_tactical_action(env)
        return c_act, t_act, None
    if model is None:
        raise ValueError("model must be provided when mode is not 'random' or 'scripted'")
    t0 = time.perf_counter()
    with torch.no_grad():
        out = model.forward_action_and_value(
            PolicyInputs(
                grid=torch.from_numpy(obs["grid"]).unsqueeze(0).to(device),
                scalars=torch.from_numpy(obs["scalars"]).unsqueeze(0).to(device),
                card_mask=torch.from_numpy(obs["card_mask"]).unsqueeze(0).bool().to(device),
                tile_mask=torch.from_numpy(obs["tile_mask"]).unsqueeze(0).bool().to(device),
            ),
            deterministic=False,
        )
    return int(out["card_action"][0]), int(out["tile_action"][0]), (time.perf_counter() - t0) * 1000.0


def run_episode(
    env: ClashRoyaleSimEnv,
    seed: int,
    mode: str,
    model: ClashPolicyNet | None,
    device: torch.device,
) -> EpisodeOutcome:
    """Run one evaluation match and return outcome and inference latencies."""
    obs, _ = env.reset(seed=seed)
    done = False
    ep_rew = 0.0
    latencies: list[float] = []
    info_last = {"winner": -1, "player_crowns": 0, "enemy_crowns": 0}
    while not done:
        c_act, t_act, lat = _select_action(env, obs, mode, model, device)
        if lat is not None:
            latencies.append(lat)
        obs, r, term, trunc, info = env.step((c_act, t_act))
        ep_rew += r
        done = term or trunc
        info_last = {
            "winner": int(info["winner"]),
            "player_crowns": int(info["player_crowns"]),
            "enemy_crowns": int(info["enemy_crowns"]),
        }
    return EpisodeOutcome(
        winner=info_last["winner"],
        total_reward=ep_rew,
        player_crowns=info_last["player_crowns"],
        enemy_crowns=info_last["enemy_crowns"],
        latencies_ms=latencies,
    )


def summarize(policy_name: str, outcomes: list[EpisodeOutcome]) -> dict[str, float | int | str]:
    """Aggregate episode outcomes into win-rate, reward, crown, and latency metrics."""
    wins, losses, draws = 0, 0, 0
    rewards, p_crowns, e_crowns, all_lat = [], [], [], []
    for outcome in outcomes:
        if outcome.winner == 0:
            wins += 1
        elif outcome.winner == 1:
            losses += 1
        else:
            draws += 1
        rewards.append(outcome.total_reward)
        p_crowns.append(outcome.player_crowns)
        e_crowns.append(outcome.enemy_crowns)
        all_lat.extend(outcome.latencies_ms)
    episodes = len(outcomes)
    return {
        "name": policy_name,
        "episodes": episodes,
        "win_rate": round(wins / max(episodes, 1), 3),
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "mean_reward": round(float(np.mean(rewards)), 3),
        "avg_player_crowns": round(float(np.mean(p_crowns)), 2),
        "avg_enemy_crowns": round(float(np.mean(e_crowns)), 2),
        "mean_latency_ms": round(float(np.mean(all_lat)) if all_lat else 0.0, 2),
    }


@dataclass(frozen=True)
class EvalConfig:
    """Configuration for multi-episode policy evaluation."""

    ckpt_path: Path | None = None
    mode: str = "model"
    episodes: int = 20
    opponent_mode: str = "curriculum"
    seed: int = 1000


def evaluate_policy(policy_name: str, eval_cfg: EvalConfig = EvalConfig()) -> dict[str, float | int | str]:
    """Evaluate a random, scripted, or checkpointed policy over multiple matches."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model: ClashPolicyNet | None = None
    if eval_cfg.mode == "model":
        model = ClashPolicyNet().to(device)
        if eval_cfg.ckpt_path is not None and eval_cfg.ckpt_path.exists():
            verify_checkpoint_sha256(eval_cfg.ckpt_path)
            ckpt = torch.load(eval_cfg.ckpt_path, map_location=device, weights_only=True)
            model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
    env = ClashRoyaleSimEnv(opponent_mode=eval_cfg.opponent_mode, seed=eval_cfg.seed)
    outcomes = [run_episode(env, eval_cfg.seed + ep, eval_cfg.mode, model, device) for ep in range(eval_cfg.episodes)]
    return summarize(policy_name, outcomes)


def format_report(results: list[dict[str, float | int | str]]) -> None:
    """Log formatted benchmark table to logger."""
    logger.info("\n=== Clash Royale Agent Benchmark ===")
    for r in results:
        logger.info(
            "%-22s | WinRate=%.1f%% | MeanRew=%+.2f | Crowns=%.2f-%.2f | Latency=%.2fms",
            r["name"],
            float(r["win_rate"]) * 100.0,
            float(r["mean_reward"]),
            float(r["avg_player_crowns"]),
            float(r["avg_enemy_crowns"]),
            float(r["mean_latency_ms"]),
        )


def _plot_comparison(results: list[dict[str, float | int | str]], episodes: int, out_dir: Path) -> None:
    """Render baseline win-rate bar chart to baseline_comparison.png."""
    names = [str(r["name"]) for r in results]
    win_rates = [float(r["win_rate"]) * 100.0 for r in results]
    fig, ax = plt.subplots(figsize=(9, 4))
    bars = ax.bar(names, win_rates, color=list(BAR_PALETTE[: len(names)]))
    ax.set_ylabel("Win Rate (%)")
    ax.set_title(f"Baseline & Training Progression Comparison ({episodes} Matches Each)")
    ax.set_ylim(0, 105)
    for bar, val in zip(bars, win_rates, strict=True):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 2, f"{val:.1f}%", ha="center", fontsize=9)
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    plt.savefig(out_dir / "baseline_comparison.png", dpi=140)
    plt.close(fig)


def main() -> None:
    """CLI entry point to benchmark policies and export summary plots and JSON."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description="Benchmark baselines vs trained checkpoints")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--opponent-mode", type=str, default="curriculum")
    parser.add_argument("--ckpt-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--out-dir", type=Path, default=Path("logs"))
    args = parser.parse_args()

    candidates: list[tuple[str, str, Path | None]] = [
        ("Random Baseline", "random", None),
        ("Scripted Bot", "scripted", None),
    ]
    ckpt_specs = [
        ("Epoch 1 (Untrained)", "ppo_epoch_001.pt"),
        ("Imitation (BC)", "bc_best.pt"),
        ("Final PPO", "ppo_latest.pt"),
        ("Best PPO", "ppo_best.pt"),
    ]
    for label, fname in ckpt_specs:
        p = args.ckpt_dir / fname
        if p.exists():
            candidates.append((label, "model", p))

    results = [
        evaluate_policy(
            name,
            EvalConfig(ckpt_path=p, mode=mode, episodes=args.episodes, opponent_mode=args.opponent_mode),
        )
        for name, mode, p in candidates
    ]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "baseline_eval.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    format_report(results)
    _plot_comparison(results, args.episodes, args.out_dir)


if __name__ == "__main__":
    main()
