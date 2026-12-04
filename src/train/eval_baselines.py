"""Evaluate and compare Random, Scripted, Epoch-1, BC, and Final PPO checkpoints."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.env.cr_sim import ClashRoyaleSimEnv
from src.model.policy_net import ClashPolicyNet
from src.train.heuristics import scripted_tactical_action


def evaluate_policy(
    policy_name: str,
    ckpt_path: Path | None = None,
    mode: str = "model",
    episodes: int = 20,
    opponent_mode: str = "curriculum",
    seed: int = 1000,
) -> dict[str, float | str]:
    """Evaluate a random, scripted, or checkpointed policy over multiple matches."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = None
    if mode == "model":
        model = ClashPolicyNet().to(device)
        if ckpt_path is not None and ckpt_path.exists():
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
            model.load_state_dict(ckpt["model_state_dict"])
        model.eval()

    env = ClashRoyaleSimEnv(opponent_mode=opponent_mode, seed=seed)
    wins, losses, draws = 0, 0, 0
    total_rewards, p_crowns_list, e_crowns_list, latencies_ms = [], [], [], []

    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        done = False
        ep_rew = 0.0
        while not done:
            if mode == "random":
                valid_c = np.flatnonzero(obs["card_mask"])
                c_act = int(env.rng.choice(valid_c))
                valid_t = np.flatnonzero(obs["tile_mask"][c_act])
                t_act = int(env.rng.choice(valid_t))
            elif mode == "scripted":
                c_act, t_act = scripted_tactical_action(env)
            else:
                if model is None:
                    raise ValueError("model must be provided when mode is not 'random' or 'scripted'")
                t0 = time.perf_counter()
                with torch.no_grad():
                    g = torch.from_numpy(obs["grid"]).unsqueeze(0).to(device)
                    s = torch.from_numpy(obs["scalars"]).unsqueeze(0).to(device)
                    cm = torch.from_numpy(obs["card_mask"]).unsqueeze(0).bool().to(device)
                    tm = torch.from_numpy(obs["tile_mask"]).unsqueeze(0).bool().to(device)
                    out = model.forward_action_and_value(g, s, cm, tm, deterministic=False)
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                c_act = int(out["card_action"][0])
                t_act = int(out["tile_action"][0])

            obs, r, term, trunc, info = env.step((c_act, t_act))
            ep_rew += r
            done = term or trunc

        w = info.get("winner")
        if w == 0:
            wins += 1
        elif w == 1:
            losses += 1
        else:
            draws += 1
        total_rewards.append(ep_rew)
        p_crowns_list.append(info["player_crowns"])
        e_crowns_list.append(info["enemy_crowns"])

    return {
        "name": policy_name,
        "episodes": episodes,
        "win_rate": round(wins / max(episodes, 1), 3),
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "mean_reward": round(float(np.mean(total_rewards)), 3),
        "avg_player_crowns": round(float(np.mean(p_crowns_list)), 2),
        "avg_enemy_crowns": round(float(np.mean(e_crowns_list)), 2),
        "mean_latency_ms": round(float(np.mean(latencies_ms)) if latencies_ms else 0.0, 2),
    }


def main() -> None:
    """CLI entry point to benchmark policies and export summary plots and JSON."""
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
    for label, fname in [
        ("Epoch 1 (Untrained)", "ppo_epoch_001.pt"),
        ("Imitation (BC)", "bc_best.pt"),
        ("Final PPO", "ppo_latest.pt"),
        ("Best PPO", "ppo_best.pt"),
    ]:
        p = args.ckpt_dir / fname
        if p.exists():
            candidates.append((label, "model", p))

    results = [
        evaluate_policy(name, ckpt_path=p, mode=mode, episodes=args.episodes, opponent_mode=args.opponent_mode)
        for name, mode, p in candidates
    ]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "baseline_eval.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("\n=== Clash Royale Agent Benchmark ===")
    for r in results:
        print(
            f"{r['name']:22s} | WinRate={r['win_rate']:.1%} | MeanRew={r['mean_reward']:+.2f} "
            f"| Crowns={r['avg_player_crowns']:.2f}-{r['avg_enemy_crowns']:.2f} | Latency={r['mean_latency_ms']:.2f}ms"
        )

    names = [str(r["name"]) for r in results]
    win_rates = [float(r["win_rate"]) * 100.0 for r in results]
    fig, ax = plt.subplots(figsize=(9, 4))
    palette = ["#94a3b8", "#f59e0b", "#ef4444", "#3b82f6", "#16a34a", "#059669"][: len(names)]
    bars = ax.bar(names, win_rates, color=palette)
    ax.set_ylabel("Win Rate (%)")
    ax.set_title(f"Baseline & Training Progression Comparison ({args.episodes} Matches Each)")
    ax.set_ylim(0, 105)
    for bar, val in zip(bars, win_rates, strict=True):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 2, f"{val:.1f}%", ha="center", fontsize=9)
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    plt.savefig(args.out_dir / "baseline_comparison.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()
