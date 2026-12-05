"""Compact (<10M param) from-scratch PyTorch Actor-Critic network for Clash Royale."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.distributions import Categorical

from src.spec import ARENA_H, ARENA_W, GRID_CHANNELS, HAND_SIZE, NUM_CARD_ACTIONS, SCALAR_DIM, WAIT_ACTION

MAX_PARAM_BUDGET = 10_000_000
MASK_FILL_VALUE: float = -1e9
UNPLAYABLE_PROB: float = -1.0


@dataclass(frozen=True)
class PolicyInputs:
    """Bundled tensor inputs for ClashPolicyNet forward/inference calls."""

    grid: torch.Tensor
    scalars: torch.Tensor
    card_mask: torch.Tensor
    tile_mask: torch.Tensor


@dataclass(frozen=True)
class ModelConfig:
    """Immutable architecture hyper-parameters for ClashPolicyNet."""

    conv1_ch: int = 64
    conv2_ch: int = 128
    conv3_ch: int = 128
    norm_groups: int = 8
    conv_kernel: int = 3
    conv_pad: int = 1
    pool_h: int = 4
    pool_w: int = 2
    scalar_hidden: int = 128
    joint_dim: int = 256
    card_embed_dim: int = 32
    spatial_cond_dim: int = 32
    tile_hidden_ch: int = 48
    value_hidden: int = 128
    ortho_gain: float = 1.414
    head_gain: float = 0.01
    value_gain: float = 1.0


def _ortho_init(module: nn.Module, gain: float = 1.0) -> None:
    """Apply blank orthogonal weight initialization to Conv2d and Linear layers."""
    if isinstance(module, (nn.Conv2d, nn.Linear)):
        nn.init.orthogonal_(module.weight, gain=gain)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


class ClashPolicyNet(nn.Module):
    """
    From-scratch spatial-scalar Actor-Critic policy (~690K params, well under 10M limit).

    Uses blank random orthogonal initialization — zero pre-trained weights.
    """

    def __init__(
        self,
        grid_channels: int = GRID_CHANNELS,
        scalar_dim: int = SCALAR_DIM,
        arena_h: int = ARENA_H,
        arena_w: int = ARENA_W,
        config: ModelConfig = ModelConfig(),
    ) -> None:
        """Build spatial Conv2D + scalar MLP actor-critic heads and enforce <10M budget."""
        super().__init__()
        self.config = config
        self.arena_h = arena_h
        self.arena_w = arena_w
        self.num_tiles = arena_h * arena_w

        self.spatial_conv, self.spatial_pool = self._build_spatial_encoder(grid_channels, config)
        self.scalar_mlp, self.joint_mlp = self._build_scalar_encoder(scalar_dim, config)
        self._build_heads(config)
        self._init_weights(config)

        param_count = self.count_parameters()
        if param_count >= MAX_PARAM_BUDGET:
            raise ValueError(f"Parameter count {param_count} exceeds {MAX_PARAM_BUDGET}")

    @staticmethod
    def _build_spatial_encoder(grid_channels: int, cfg: ModelConfig) -> tuple[nn.Sequential, nn.Sequential]:
        """Build 3-layer Conv2d spatial trunk and adaptive pooling projection."""
        conv = nn.Sequential(
            nn.Conv2d(grid_channels, cfg.conv1_ch, kernel_size=cfg.conv_kernel, padding=cfg.conv_pad),
            nn.GroupNorm(cfg.norm_groups, cfg.conv1_ch),
            nn.SiLU(),
            nn.Conv2d(cfg.conv1_ch, cfg.conv2_ch, kernel_size=cfg.conv_kernel, padding=cfg.conv_pad),
            nn.GroupNorm(cfg.norm_groups, cfg.conv2_ch),
            nn.SiLU(),
            nn.Conv2d(cfg.conv2_ch, cfg.conv3_ch, kernel_size=cfg.conv_kernel, padding=cfg.conv_pad),
            nn.GroupNorm(cfg.norm_groups, cfg.conv3_ch),
            nn.SiLU(),
        )
        pool = nn.Sequential(
            nn.AdaptiveAvgPool2d((cfg.pool_h, cfg.pool_w)),
            nn.Flatten(),
            nn.Linear(cfg.conv3_ch * cfg.pool_h * cfg.pool_w, cfg.joint_dim),
            nn.LayerNorm(cfg.joint_dim),
            nn.SiLU(),
        )
        return conv, pool

    @staticmethod
    def _build_scalar_encoder(scalar_dim: int, cfg: ModelConfig) -> tuple[nn.Sequential, nn.Sequential]:
        """Build scalar MLP and joint spatial+scalar fusion MLP."""
        scalar_mlp = nn.Sequential(
            nn.Linear(scalar_dim, cfg.scalar_hidden),
            nn.LayerNorm(cfg.scalar_hidden),
            nn.SiLU(),
            nn.Linear(cfg.scalar_hidden, cfg.scalar_hidden),
            nn.SiLU(),
        )
        joint_mlp = nn.Sequential(
            nn.Linear(cfg.joint_dim + cfg.scalar_hidden, cfg.joint_dim),
            nn.LayerNorm(cfg.joint_dim),
            nn.SiLU(),
        )
        return scalar_mlp, joint_mlp

    def _build_heads(self, cfg: ModelConfig) -> None:
        """Construct card, conditioned tile-heatmap, and value output heads."""
        self.card_head = nn.Linear(cfg.joint_dim, NUM_CARD_ACTIONS)
        self.card_embed = nn.Embedding(NUM_CARD_ACTIONS, cfg.card_embed_dim)
        self.joint_spatial_proj = nn.Linear(cfg.joint_dim + cfg.card_embed_dim, cfg.spatial_cond_dim)
        self.map_reduce = nn.Conv2d(cfg.conv3_ch, cfg.spatial_cond_dim, kernel_size=1)
        self.tile_decoder = nn.Sequential(
            nn.Conv2d(
                cfg.spatial_cond_dim + cfg.spatial_cond_dim,
                cfg.tile_hidden_ch,
                kernel_size=cfg.conv_kernel,
                padding=cfg.conv_pad,
            ),
            nn.SiLU(),
            nn.Conv2d(cfg.tile_hidden_ch, 1, kernel_size=1),
        )
        self.value_head = nn.Sequential(
            nn.Linear(cfg.joint_dim, cfg.value_hidden),
            nn.SiLU(),
            nn.Linear(cfg.value_hidden, 1),
        )

    def _init_weights(self, cfg: ModelConfig) -> None:
        """Initialize all layers from blank orthogonal weights."""
        self.apply(lambda m: _ortho_init(m, gain=cfg.ortho_gain))
        _ortho_init(self.card_head, gain=cfg.head_gain)
        _ortho_init(self.tile_decoder[-1], gain=cfg.head_gain)
        _ortho_init(self.value_head[-1], gain=cfg.value_gain)

    def count_parameters(self) -> int:
        """Return total number of trainable scalar parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def encode(self, grid: torch.Tensor, scalars: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode spatial grid and scalar state into feature map and joint embedding."""
        feat_map = self.spatial_conv(grid)  # (B, 128, 32, 18)
        pooled = self.spatial_pool(feat_map)
        scal = self.scalar_mlp(scalars)
        joint = self.joint_mlp(torch.cat([pooled, scal], dim=-1))
        return feat_map, joint

    def card_logits(self, joint: torch.Tensor, card_mask: torch.Tensor) -> torch.Tensor:
        """Compute masked logits over the 4 card slots and WAIT action."""
        logits = self.card_head(joint)
        masked: torch.Tensor = logits.masked_fill(~card_mask, MASK_FILL_VALUE)
        return masked

    def tile_logits(
        self,
        feat_map: torch.Tensor,
        joint: torch.Tensor,
        card_action: torch.Tensor,
        tile_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute (B, 576) tile logits conditioned on chosen card slot."""
        b = feat_map.shape[0]
        c_emb = self.card_embed(card_action)
        cond = torch.relu(self.joint_spatial_proj(torch.cat([joint, c_emb], dim=-1)))
        cond_map = cond.view(b, self.config.spatial_cond_dim, 1, 1).expand(-1, -1, self.arena_h, self.arena_w)
        reduced = torch.relu(self.map_reduce(feat_map))
        logits = self.tile_decoder(torch.cat([reduced, cond_map], dim=1)).view(b, self.num_tiles)

        # Select per-sample valid tile mask for the chosen card
        chosen_mask = tile_mask[torch.arange(b, device=tile_mask.device), card_action]
        masked: torch.Tensor = logits.masked_fill(~chosen_mask, MASK_FILL_VALUE)
        return masked

    def forward_action_and_value(
        self,
        inputs: PolicyInputs,
        *,
        card_action: torch.Tensor | None = None,
        tile_action: torch.Tensor | None = None,
        deterministic: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Sample or select card and tile actions with log-probs, entropy, and value."""
        feat_map, joint = self.encode(inputs.grid, inputs.scalars)
        c_logits = self.card_logits(joint, inputs.card_mask)
        c_dist = Categorical(logits=c_logits)

        if card_action is None:
            card_action = torch.argmax(c_logits, dim=-1) if deterministic else c_dist.sample()

        t_logits = self.tile_logits(feat_map, joint, card_action, inputs.tile_mask)
        t_dist = Categorical(logits=t_logits)

        if tile_action is None:
            tile_action = torch.argmax(t_logits, dim=-1) if deterministic else t_dist.sample()

        # Only include tile log-prob & entropy when actually playing a card
        is_play = (card_action != WAIT_ACTION).float()
        log_prob = c_dist.log_prob(card_action) + is_play * t_dist.log_prob(tile_action)
        entropy = c_dist.entropy() + is_play * t_dist.entropy()
        value = self.value_head(joint).squeeze(-1)

        return {
            "card_action": card_action,
            "tile_action": tile_action,
            "log_prob": log_prob,
            "entropy": entropy,
            "value": value,
            "card_probs": c_dist.probs,
            "tile_probs": t_dist.probs,
            "card_logits": c_logits,
            "tile_logits": t_logits,
        }

    @torch.no_grad()
    def predict_with_heatmap(
        self,
        inputs: PolicyInputs,
        *,
        deterministic: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Run inference and return best action + spatial placement heatmap for dashboard."""
        out = self.forward_action_and_value(inputs, deterministic=deterministic)
        # If model chose WAIT, also compute best playable card's heatmap for visualization
        b = inputs.grid.shape[0]
        if b == 1 and int(out["card_action"][0]) == WAIT_ACTION:
            playable = inputs.card_mask[0, :HAND_SIZE]
            if bool(playable.any()):
                feat_map, joint = self.encode(inputs.grid, inputs.scalars)
                c_probs = out["card_probs"][0, :HAND_SIZE].clone()
                c_probs[~playable] = UNPLAYABLE_PROB
                best_card = torch.argmax(c_probs).unsqueeze(0)
                t_logits = self.tile_logits(feat_map, joint, best_card, inputs.tile_mask)
                out["preview_heatmap"] = torch.softmax(t_logits, dim=-1).view(self.arena_h, self.arena_w)
                out["preview_card_slot"] = best_card
                return out
        out["preview_heatmap"] = out["tile_probs"].view(-1, self.arena_h, self.arena_w)[0]
        out["preview_card_slot"] = out["card_action"][0:1]
        return out
