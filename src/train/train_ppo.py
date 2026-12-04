"""From-scratch PPO trainer with optional BC warm-start & auxiliary imitation loss."""

from __future__ import annotations

import argparse
import csv
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import gymnasium as gym
import matplotlib
import numpy as np
import torch
import torch.nn.functional as F

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.env.cr_sim import ClashRoyaleSimEnv
from src.env.state_encoder import ARENA_H, ARENA_W, GRID_CHANNELS, NUM_TILES, SCALAR_DIM
from src.model.policy_net import ClashPolicyNet
from src.train.train_bc import load_demo_dataset


def make_env(opponent_mode: str, seed: int) -> Callable[[], ClashRoyaleSimEnv]:
    """Create a deferred factory returning a seeded ClashRoyaleSimEnv instance."""

    def _thunk() -> ClashRoyaleSimEnv:
        """Instantiate a seeded simulator environment for SyncVectorEnv."""
        return ClashRoyaleSimEnv(opponent_mode=opponent_mode, seed=seed)

    return _thunk


def save_training_plot(csv_path: Path, plot_path: Path) -> None:
    """Render training progression curves from metrics CSV to a PNG chart."""
    updates, rewards, win_rates, p_losses = [], [], [], []
    with csv_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            updates.append(int(row["update"]))
            rewards.append(float(row["mean_ep_reward"]))
            win_rates.append(float(row["win_rate"]))
            p_losses.append(float(row["policy_loss"]))
    if not updates:
        return

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    axes[0].plot(updates, win_rates, color="#2563eb", linewidth=2)
    axes[0].set_title("Win Rate Progression")
    axes[0].set_xlabel("PPO Update")
    axes[0].set_ylabel("Win Rate")
    axes[0].set_ylim(0.0, 1.05)
    axes[0].grid(alpha=0.3)

    axes[1].plot(updates, rewards, color="#16a34a", linewidth=2)
    axes[1].set_title("Mean Episode Reward")
    axes[1].set_xlabel("PPO Update")
    axes[1].set_ylabel("Reward")
    axes[1].grid(alpha=0.3)

    axes[2].plot(updates, p_losses, color="#dc2626", linewidth=2)
    axes[2].set_title("Policy Loss")
    axes[2].set_xlabel("PPO Update")
    axes[2].set_ylabel("Loss")
    axes[2].grid(alpha=0.3)

    plt.tight_layout()
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(plot_path, dpi=140)
    plt.close(fig)


def train_ppo(
    total_timesteps: int = 200_000,
    num_envs: int = 8,
    num_steps: int = 128,
    lr: float = 3e-4,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    clip_coef: float = 0.2,
    ent_coef: float = 0.02,
    vf_coef: float = 0.5,
    update_epochs: int = 4,
    minibatch_size: int = 256,
    opponent_mode: str = "curriculum",
    init_ckpt: Path | None = None,
    bc_data: Path | None = None,
    bc_coef: float = 0.0,
    ckpt_dir: Path = Path("checkpoints"),
    log_dir: Path = Path("logs"),
    seed: int = 42,
) -> Path:
    """Train ClashPolicyNet using vectorized PPO with optional BC regularization."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    envs = gym.vector.SyncVectorEnv([make_env(opponent_mode, seed + i) for i in range(num_envs)])
    model = ClashPolicyNet().to(device)
    print(f"Initialized ClashPolicyNet from blank weights: {model.count_parameters():,} params on {device}")

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    # Save blank random-weight Epoch 1 baseline BEFORE loading any BC warm-start
    torch.save(
        {"model_state_dict": model.state_dict(), "param_count": model.count_parameters(), "update": 0},
        ckpt_dir / "ppo_epoch_001.pt",
    )

    if init_ckpt is not None and init_ckpt.exists():
        ckpt = torch.load(init_ckpt, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"])
        print(f"Loaded initial weights from {init_ckpt}")

    bc_tensors = None
    if bc_data is not None and bc_data.exists() and bc_coef > 0:
        ds = load_demo_dataset(bc_data)
        bc_tensors = ds.tensors
        print(f"Loaded {len(ds)} auxiliary BC samples (bc_coef={bc_coef})")

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, eps=1e-5)

    csv_path = log_dir / "training_metrics.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerow(
            ["update", "timesteps", "mean_ep_reward", "win_rate", "policy_loss", "value_loss", "entropy", "sps"]
        )

    batch_size = num_envs * num_steps
    num_updates = max(1, total_timesteps // batch_size)

    # Pre-allocate rollout buffers
    b_grid = torch.zeros((num_steps, num_envs, GRID_CHANNELS, ARENA_H, ARENA_W), dtype=torch.float32, device=device)
    b_scal = torch.zeros((num_steps, num_envs, SCALAR_DIM), dtype=torch.float32, device=device)
    b_cmask = torch.zeros((num_steps, num_envs, 5), dtype=torch.bool, device=device)
    b_tmask = torch.zeros((num_steps, num_envs, 5, NUM_TILES), dtype=torch.bool, device=device)
    b_cact = torch.zeros((num_steps, num_envs), dtype=torch.long, device=device)
    b_tact = torch.zeros((num_steps, num_envs), dtype=torch.long, device=device)
    b_logp = torch.zeros((num_steps, num_envs), dtype=torch.float32, device=device)
    b_rew = torch.zeros((num_steps, num_envs), dtype=torch.float32, device=device)
    b_done = torch.zeros((num_steps, num_envs), dtype=torch.float32, device=device)
    b_val = torch.zeros((num_steps, num_envs), dtype=torch.float32, device=device)

    obs: Any
    rewards: Any
    terms: Any
    truncs: Any
    obs, _ = envs.reset(seed=seed)
    next_done = torch.zeros(num_envs, dtype=torch.float32, device=device)
    ep_returns = np.zeros(num_envs, dtype=np.float32)
    recent_returns: list[float] = []
    recent_wins: list[float] = []
    best_win_rate = -1.0
    global_step = 0
    start_time = time.time()

    for update in range(1, num_updates + 1):
        model.eval()
        for step in range(num_steps):
            global_step += num_envs
            g_t = torch.from_numpy(obs["grid"]).to(device)
            s_t = torch.from_numpy(obs["scalars"]).to(device)
            cm_t = torch.from_numpy(obs["card_mask"]).bool().to(device)
            tm_t = torch.from_numpy(obs["tile_mask"]).bool().to(device)

            b_grid[step] = g_t
            b_scal[step] = s_t
            b_cmask[step] = cm_t
            b_tmask[step] = tm_t
            b_done[step] = next_done

            with torch.no_grad():
                out = model.forward_action_and_value(g_t, s_t, cm_t, tm_t)

            b_cact[step] = out["card_action"]
            b_tact[step] = out["tile_action"]
            b_logp[step] = out["log_prob"]
            b_val[step] = out["value"]

            actions = np.stack(
                [out["card_action"].cpu().numpy(), out["tile_action"].cpu().numpy()], axis=-1
            )
            obs, rewards, terms, truncs, infos = envs.step(actions)
            dones = np.logical_or(terms, truncs)
            b_rew[step] = torch.from_numpy(rewards).float().to(device)
            next_done = torch.from_numpy(dones.astype(np.float32)).to(device)
            ep_returns += rewards

            for env_i in range(num_envs):
                if dones[env_i]:
                    recent_returns.append(float(ep_returns[env_i]))
                    ep_returns[env_i] = 0.0
                    if "winner" in infos:
                        w = infos["winner"][env_i]
                        recent_wins.append(1.0 if w == 0 else 0.0)

        # Compute GAE advantages
        with torch.no_grad():
            g_last = torch.from_numpy(obs["grid"]).to(device)
            s_last = torch.from_numpy(obs["scalars"]).to(device)
            _, joint_last = model.encode(g_last, s_last)
            next_value = model.value_head(joint_last).squeeze(-1)
            advantages = torch.zeros_like(b_rew)
            last_gae = 0.0
            for t in reversed(range(num_steps)):
                if t == num_steps - 1:
                    next_nonterminal = 1.0 - next_done
                    next_values = next_value
                else:
                    next_nonterminal = 1.0 - b_done[t + 1]
                    next_values = b_val[t + 1]
                delta = b_rew[t] + gamma * next_values * next_nonterminal - b_val[t]
                last_gae = delta + gamma * gae_lambda * next_nonterminal * last_gae
                advantages[t] = last_gae
            returns = advantages + b_val

        # Flatten batch
        f_grid = b_grid.reshape(-1, GRID_CHANNELS, ARENA_H, ARENA_W)
        f_scal = b_scal.reshape(-1, SCALAR_DIM)
        f_cmask = b_cmask.reshape(-1, 5)
        f_tmask = b_tmask.reshape(-1, 5, NUM_TILES)
        f_cact = b_cact.reshape(-1)
        f_tact = b_tact.reshape(-1)
        f_logp = b_logp.reshape(-1)
        f_adv = advantages.reshape(-1)
        f_ret = returns.reshape(-1)

        model.train()
        inds = np.arange(batch_size)
        pg_losses, v_losses, ent_losses = [], [], []
        for _ in range(update_epochs):
            np.random.shuffle(inds)
            for start in range(0, batch_size, minibatch_size):
                mb = inds[start : start + minibatch_size]
                out = model.forward_action_and_value(
                    f_grid[mb], f_scal[mb], f_cmask[mb], f_tmask[mb], f_cact[mb], f_tact[mb]
                )
                logratio = out["log_prob"] - f_logp[mb]
                ratio = logratio.exp()

                mb_adv = f_adv[mb]
                mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                pg_loss1 = -mb_adv * ratio
                pg_loss2 = -mb_adv * torch.clamp(ratio, 1 - clip_coef, 1 + clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()
                v_loss = 0.5 * ((out["value"] - f_ret[mb]) ** 2).mean()
                entropy_loss = out["entropy"].mean()

                loss = pg_loss - ent_coef * entropy_loss + vf_coef * v_loss

                # Optional midway auxiliary BC regularization from recorded human dataset
                if bc_tensors is not None:
                    bc_idx = torch.randint(0, len(bc_tensors[0]), (min(len(mb), len(bc_tensors[0])),))
                    bg = bc_tensors[0][bc_idx].to(device)
                    bs = bc_tensors[1][bc_idx].to(device)
                    bcm = bc_tensors[2][bc_idx].to(device)
                    btm = bc_tensors[3][bc_idx].to(device)
                    bca = bc_tensors[4][bc_idx].to(device)
                    bta = bc_tensors[5][bc_idx].to(device)

                    fm, jn = model.encode(bg, bs)
                    cl = model.card_logits(jn, bcm)
                    bc_loss = F.cross_entropy(cl, bca)
                    pm = bca != 4
                    if bool(pm.any()):
                        tl = model.tile_logits(fm[pm], jn[pm], bca[pm], btm[pm])
                        bc_loss = bc_loss + F.cross_entropy(tl, bta[pm])
                    loss = loss + bc_coef * bc_loss

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                optimizer.step()

                pg_losses.append(float(pg_loss.item()))
                v_losses.append(float(v_loss.item()))
                ent_losses.append(float(entropy_loss.item()))

        mean_ret = float(np.mean(recent_returns[-40:])) if recent_returns else 0.0
        win_rate = float(np.mean(recent_wins[-40:])) if recent_wins else 0.0
        sps = int(global_step / max(time.time() - start_time, 1e-3))

        with csv_path.open("a", encoding="utf-8", newline="") as f:
            csv.writer(f).writerow(
                [
                    update,
                    global_step,
                    f"{mean_ret:.3f}",
                    f"{win_rate:.3f}",
                    f"{np.mean(pg_losses):.4f}",
                    f"{np.mean(v_losses):.4f}",
                    f"{np.mean(ent_losses):.4f}",
                    sps,
                ]
            )

        if update == 1 or update % max(1, num_updates // 10) == 0 or update == num_updates:
            print(
                f"[Update {update:03d}/{num_updates} | steps={global_step:,} | SPS={sps}] "
                f"win_rate={win_rate:.2f} mean_rew={mean_ret:+.2f} pg_loss={np.mean(pg_losses):.4f}"
            )
            save_training_plot(csv_path, log_dir / "training_curves.png")

        ckpt_payload = {
            "model_state_dict": model.state_dict(),
            "param_count": model.count_parameters(),
            "update": update,
            "timesteps": global_step,
            "win_rate": win_rate,
            "mean_ep_reward": mean_ret,
        }
        torch.save(ckpt_payload, ckpt_dir / "ppo_latest.pt")
        if win_rate >= best_win_rate and len(recent_wins) >= 25:
            best_win_rate = win_rate
            torch.save(ckpt_payload, ckpt_dir / "ppo_best.pt")

    envs.close()
    save_training_plot(csv_path, log_dir / "training_curves.png")
    return ckpt_dir / "ppo_latest.pt"


def main() -> None:
    """CLI entry point for PPO reinforcement learning training."""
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

    train_ppo(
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


if __name__ == "__main__":
    main()
