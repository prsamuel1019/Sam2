"""Compact (<10M param) from-scratch PyTorch Actor-Critic network for Clash Royale."""

from __future__ import annotations

import torch
from torch import nn
from torch.distributions import Categorical

from src.spec import ARENA_H, ARENA_W, GRID_CHANNELS, HAND_SIZE, NUM_CARD_ACTIONS, SCALAR_DIM, WAIT_ACTION

MAX_PARAM_BUDGET = 10_000_000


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
    ) -> None:
        """Build spatial Conv2D + scalar MLP actor-critic heads and enforce <10M budget."""
        super().__init__()
        self.arena_h = arena_h
        self.arena_w = arena_w
        self.num_tiles = arena_h * arena_w

        self.spatial_conv, self.spatial_pool = self._build_spatial_encoder(grid_channels)
        self.scalar_mlp, self.joint_mlp = self._build_scalar_encoder(scalar_dim)
        self._build_heads()
        self._init_weights()

        param_count = self.count_parameters()
        if param_count >= MAX_PARAM_BUDGET:
            raise ValueError(f"Parameter count {param_count} exceeds {MAX_PARAM_BUDGET}")

    @staticmethod
    def _build_spatial_encoder(grid_channels: int) -> tuple[nn.Sequential, nn.Sequential]:
        """Build 3-layer Conv2d spatial trunk and adaptive pooling projection."""
        conv = nn.Sequential(
            nn.Conv2d(grid_channels, 64, kernel_size=3, padding=1),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.GroupNorm(8, 128),
            nn.SiLU(),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.GroupNorm(8, 128),
            nn.SiLU(),
        )
        pool = nn.Sequential(
            nn.AdaptiveAvgPool2d((4, 2)),
            nn.Flatten(),
            nn.Linear(128 * 4 * 2, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
        )
        return conv, pool

    @staticmethod
    def _build_scalar_encoder(scalar_dim: int) -> tuple[nn.Sequential, nn.Sequential]:
        """Build scalar MLP and joint spatial+scalar fusion MLP."""
        scalar_mlp = nn.Sequential(
            nn.Linear(scalar_dim, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Linear(128, 128),
            nn.SiLU(),
        )
        joint_mlp = nn.Sequential(
            nn.Linear(256 + 128, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
        )
        return scalar_mlp, joint_mlp

    def _build_heads(self) -> None:
        """Construct card, conditioned tile-heatmap, and value output heads."""
        self.card_head = nn.Linear(256, NUM_CARD_ACTIONS)
        self.card_embed = nn.Embedding(NUM_CARD_ACTIONS, 32)
        self.joint_spatial_proj = nn.Linear(256 + 32, 32)
        self.map_reduce = nn.Conv2d(128, 32, kernel_size=1)
        self.tile_decoder = nn.Sequential(
            nn.Conv2d(64, 48, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(48, 1, kernel_size=1),
        )
        self.value_head = nn.Sequential(
            nn.Linear(256, 128),
            nn.SiLU(),
            nn.Linear(128, 1),
        )

    def _init_weights(self) -> None:
        """Initialize all layers from blank orthogonal weights."""
        self.apply(lambda m: _ortho_init(m, gain=1.414))
        _ortho_init(self.card_head, gain=0.01)
        _ortho_init(self.tile_decoder[-1], gain=0.01)
        _ortho_init(self.value_head[-1], gain=1.0)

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
        masked: torch.Tensor = logits.masked_fill(~card_mask, -1e9)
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
        cond_map = cond.view(b, 32, 1, 1).expand(-1, -1, self.arena_h, self.arena_w)
        reduced = torch.relu(self.map_reduce(feat_map))
        logits = self.tile_decoder(torch.cat([reduced, cond_map], dim=1)).view(b, self.num_tiles)

        # Select per-sample valid tile mask for the chosen card
        chosen_mask = tile_mask[torch.arange(b, device=tile_mask.device), card_action]
        masked: torch.Tensor = logits.masked_fill(~chosen_mask, -1e9)
        return masked

    def forward_action_and_value(  # noqa: PLR0913, PLR0917 — Gymnasium actor-critic API requires these 7 args
        self,
        grid: torch.Tensor,
        scalars: torch.Tensor,
        card_mask: torch.Tensor,
        tile_mask: torch.Tensor,
        card_action: torch.Tensor | None = None,
        tile_action: torch.Tensor | None = None,
        deterministic: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Sample or select card and tile actions with log-probs, entropy, and value."""
        feat_map, joint = self.encode(grid, scalars)
        c_logits = self.card_logits(joint, card_mask)
        c_dist = Categorical(logits=c_logits)

        if card_action is None:
            card_action = torch.argmax(c_logits, dim=-1) if deterministic else c_dist.sample()

        t_logits = self.tile_logits(feat_map, joint, card_action, tile_mask)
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
        grid: torch.Tensor,
        scalars: torch.Tensor,
        card_mask: torch.Tensor,
        tile_mask: torch.Tensor,
        deterministic: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Run inference and return best action + spatial placement heatmap for dashboard."""
        out = self.forward_action_and_value(grid, scalars, card_mask, tile_mask, deterministic=deterministic)
        # If model chose WAIT, also compute best playable card's heatmap for visualization
        b = grid.shape[0]
        if b == 1 and int(out["card_action"][0]) == WAIT_ACTION:
            playable = card_mask[0, :HAND_SIZE]
            if bool(playable.any()):
                feat_map, joint = self.encode(grid, scalars)
                c_probs = out["card_probs"][0, :HAND_SIZE].clone()
                c_probs[~playable] = -1.0
                best_card = torch.argmax(c_probs).unsqueeze(0)
                t_logits = self.tile_logits(feat_map, joint, best_card, tile_mask)
                out["preview_heatmap"] = torch.softmax(t_logits, dim=-1).view(self.arena_h, self.arena_w)
                out["preview_card_slot"] = best_card
                return out
        out["preview_heatmap"] = out["tile_probs"].view(-1, self.arena_h, self.arena_w)[0]
        out["preview_card_slot"] = out["card_action"][0:1]
        return out
