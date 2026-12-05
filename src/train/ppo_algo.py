"""Core PPO rollout collection, GAE computation, and clipped policy updates."""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import gymnasium as gym
import numpy as np
import numpy.typing as npt
import torch
import torch.nn.functional as F

from src.model.policy_net import ClashPolicyNet, PolicyInputs
from src.spec import ARENA_H, ARENA_W, GRID_CHANNELS, NUM_CARD_ACTIONS, NUM_TILES, SCALAR_DIM, WAIT_ACTION
from src.train.ppo_config import PPOConfig, RolloutBuffer

ADV_EPS: float = 1e-8
GRAD_CLIP_NORM: float = 0.5


@dataclass
class RolloutState:
    """Mutable rollout tracking state across PPO updates."""

    obs: dict[str, np.ndarray]
    next_done: torch.Tensor
    ep_returns: np.ndarray
    recent_returns: list[float]
    recent_wins: list[float]
    global_step: int = 0


def _record_episode_completions(
    dones: np.ndarray,
    infos: dict[str, object],
    state: RolloutState,
) -> None:
    """Track completed episode returns and win outcomes."""
    winners = infos.get("winner")
    for env_i in range(len(dones)):
        if dones[env_i]:
            state.recent_returns.append(float(state.ep_returns[env_i]))
            state.ep_returns[env_i] = 0.0
            if isinstance(winners, np.ndarray):
                state.recent_wins.append(1.0 if winners[env_i] == 0 else 0.0)


@dataclass(frozen=True)
class StepBatch:
    """Vectorized environment step outputs used for truncation bootstrapping."""

    rewards: npt.NDArray[np.float64]
    terms: npt.NDArray[np.bool_]
    truncs: npt.NDArray[np.bool_]
    final_observation: object | None = None


def _bootstrap_truncated_rewards(
    model: ClashPolicyNet,
    step_out: StepBatch,
    gamma: float,
    device: torch.device,
) -> npt.NDArray[np.float64]:
    """Add gamma * V(final_observation) on time-limit truncated non-terminal steps."""
    final_obs = step_out.final_observation
    if final_obs is None or not isinstance(final_obs, (list, tuple, np.ndarray)):
        return step_out.rewards
    adjusted = step_out.rewards.copy()
    for env_i in range(len(step_out.truncs)):
        if not (step_out.truncs[env_i] and not step_out.terms[env_i]):
            continue
        obs_i = final_obs[env_i]
        if not isinstance(obs_i, dict):
            continue
        with torch.no_grad():
            g_f = torch.from_numpy(obs_i["grid"]).unsqueeze(0).to(device)
            s_f = torch.from_numpy(obs_i["scalars"]).unsqueeze(0).to(device)
            _, joint_f = model.encode(g_f, s_f)
            adjusted[env_i] += gamma * float(model.value_head(joint_f).item())
    return adjusted


def _obs_to_tensors(
    obs: dict[str, np.ndarray], device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert NumPy observation dict to device tensors."""
    return (
        torch.from_numpy(obs["grid"]).to(device),
        torch.from_numpy(obs["scalars"]).to(device),
        torch.from_numpy(obs["card_mask"]).bool().to(device),
        torch.from_numpy(obs["tile_mask"]).bool().to(device),
    )


def _step_envs(
    envs: gym.vector.SyncVectorEnv,
    actions: np.ndarray,
) -> tuple[
    dict[str, npt.NDArray[np.float32]],
    npt.NDArray[np.float64],
    npt.NDArray[np.bool_],
    npt.NDArray[np.bool_],
    dict[str, object],
]:
    """Step vectorized envs with explicit output types."""
    return cast(
        tuple[
            dict[str, npt.NDArray[np.float32]],
            npt.NDArray[np.float64],
            npt.NDArray[np.bool_],
            npt.NDArray[np.bool_],
            dict[str, object],
        ],
        envs.step(actions),
    )


def collect_rollout(
    envs: gym.vector.SyncVectorEnv,
    model: ClashPolicyNet,
    buf: RolloutBuffer,
    state: RolloutState,
    config: PPOConfig,
) -> None:
    """Collect num_steps across vectorized environments into RolloutBuffer."""
    model.eval()
    device = buf.reward.device
    num_steps, num_envs = buf.reward.shape
    for step in range(num_steps):
        state.global_step += num_envs
        g_t, s_t, cm_t, tm_t = _obs_to_tensors(state.obs, device)
        buf.grid[step], buf.scalars[step], buf.card_mask[step], buf.tile_mask[step] = g_t, s_t, cm_t, tm_t
        buf.done[step] = state.next_done

        with torch.no_grad():
            out = model.forward_action_and_value(PolicyInputs(g_t, s_t, cm_t, tm_t))
        buf.card_action[step] = out["card_action"]
        buf.tile_action[step] = out["tile_action"]
        buf.log_prob[step] = out["log_prob"]
        buf.value[step] = out["value"]

        actions = np.stack([out["card_action"].cpu().numpy(), out["tile_action"].cpu().numpy()], axis=-1)
        next_obs, rewards, terms, truncs, infos = _step_envs(envs, actions)
        state.obs = next_obs
        step_batch = StepBatch(rewards, terms, truncs, infos.get("final_observation"))
        boot_rewards = _bootstrap_truncated_rewards(model, step_batch, config.gamma, device)
        dones = np.logical_or(terms, truncs)
        buf.reward[step] = torch.from_numpy(boot_rewards).float().to(device)
        state.next_done = torch.from_numpy(dones.astype(np.float32)).to(device)
        state.ep_returns += rewards
        _record_episode_completions(dones, infos, state)


def compute_gae(
    model: ClashPolicyNet,
    buf: RolloutBuffer,
    state: RolloutState,
    config: PPOConfig,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute Generalized Advantage Estimation (GAE) returns and advantages."""
    num_steps = buf.reward.shape[0]
    with torch.no_grad():
        g_last = torch.from_numpy(state.obs["grid"]).to(device)
        s_last = torch.from_numpy(state.obs["scalars"]).to(device)
        _, joint_last = model.encode(g_last, s_last)
        next_value = model.value_head(joint_last).squeeze(-1)
        advantages = torch.zeros_like(buf.reward)
        last_gae: float | torch.Tensor = 0.0
        for t in reversed(range(num_steps)):
            next_nonterminal = 1.0 - (state.next_done if t == num_steps - 1 else buf.done[t + 1])
            next_values = next_value if t == num_steps - 1 else buf.value[t + 1]
            delta = buf.reward[t] + config.gamma * next_values * next_nonterminal - buf.value[t]
            last_gae = delta + config.gamma * config.gae_lambda * next_nonterminal * last_gae
            advantages[t] = last_gae
        return advantages, advantages + buf.value


def _bc_aux_loss(
    model: ClashPolicyNet,
    bc_tensors: tuple[torch.Tensor, ...],
    mb_size: int,
    device: torch.device,
) -> torch.Tensor:
    """Sample a minibatch of demonstration data and compute behavioral cloning loss."""
    bc_idx = torch.randint(0, len(bc_tensors[0]), (min(mb_size, len(bc_tensors[0])),))
    bg, bs = bc_tensors[0][bc_idx].to(device), bc_tensors[1][bc_idx].to(device)
    bcm, btm = bc_tensors[2][bc_idx].to(device), bc_tensors[3][bc_idx].to(device)
    bca, bta = bc_tensors[4][bc_idx].to(device), bc_tensors[5][bc_idx].to(device)

    fm, jn = model.encode(bg, bs)
    bc_loss = F.cross_entropy(model.card_logits(jn, bcm), bca)
    pm = bca != WAIT_ACTION
    if bool(pm.any()):
        bc_loss = bc_loss + F.cross_entropy(model.tile_logits(fm[pm], jn[pm], bca[pm], btm[pm]), bta[pm])
    return bc_loss


def ppo_update(
    model: ClashPolicyNet,
    optimizer: torch.optim.Optimizer,
    flat_batch: tuple[torch.Tensor, ...],
    bc_tensors: tuple[torch.Tensor, ...] | None,
    config: PPOConfig,
) -> tuple[float, float, float]:
    """Run PPO clipped policy/value minibatch updates and return mean losses."""
    f_grid, f_scal, f_cmask, f_tmask, f_cact, f_tact, f_logp, f_adv, f_ret = flat_batch
    device = f_grid.device
    batch_size = f_grid.shape[0]
    model.train()
    inds = np.arange(batch_size)
    shuffle_rng = np.random.default_rng(config.seed)
    pg_losses, v_losses, ent_losses = [], [], []

    for _ in range(config.update_epochs):
        shuffle_rng.shuffle(inds)
        for start in range(0, batch_size, config.minibatch_size):
            mb = inds[start : start + config.minibatch_size]
            out = model.forward_action_and_value(
                PolicyInputs(f_grid[mb], f_scal[mb], f_cmask[mb], f_tmask[mb]),
                card_action=f_cact[mb],
                tile_action=f_tact[mb],
            )
            ratio = (out["log_prob"] - f_logp[mb]).exp()
            mb_adv = (f_adv[mb] - f_adv[mb].mean()) / (f_adv[mb].std() + ADV_EPS)
            pg_loss1 = -mb_adv * ratio
            pg_loss2 = -mb_adv * torch.clamp(ratio, 1 - config.clip_coef, 1 + config.clip_coef)
            pg_loss = torch.max(pg_loss1, pg_loss2).mean()
            v_loss = 0.5 * ((out["value"] - f_ret[mb]) ** 2).mean()
            entropy_loss = out["entropy"].mean()
            loss = pg_loss - config.ent_coef * entropy_loss + config.vf_coef * v_loss
            if bc_tensors is not None:
                loss = loss + config.bc_coef * _bc_aux_loss(model, bc_tensors, len(mb), device)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
            optimizer.step()
            pg_losses.append(float(pg_loss.item()))
            v_losses.append(float(v_loss.item()))
            ent_losses.append(float(entropy_loss.item()))

    return float(np.mean(pg_losses)), float(np.mean(v_losses)), float(np.mean(ent_losses))


def flatten_rollout(
    buf: RolloutBuffer,
    advantages: torch.Tensor,
    returns: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    """Flatten (steps, envs, ...) rollout tensors into batch dimension."""
    return (
        buf.grid.reshape(-1, GRID_CHANNELS, ARENA_H, ARENA_W),
        buf.scalars.reshape(-1, SCALAR_DIM),
        buf.card_mask.reshape(-1, NUM_CARD_ACTIONS),
        buf.tile_mask.reshape(-1, NUM_CARD_ACTIONS, NUM_TILES),
        buf.card_action.reshape(-1),
        buf.tile_action.reshape(-1),
        buf.log_prob.reshape(-1),
        advantages.reshape(-1),
        returns.reshape(-1),
    )
