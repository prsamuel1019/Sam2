"""Checkpoint discovery and loading for the dashboard."""

from __future__ import annotations

from pathlib import Path

import torch

from src.model.policy_net import ClashPolicyNet

CHECKPOINT_PRIORITY: tuple[str, ...] = ("ppo_best.pt", "ppo_latest.pt", "bc_best.pt")


def load_best_model(ckpt_dir: Path) -> tuple[ClashPolicyNet, str]:
    """Load the highest-priority saved policy checkpoint or initialize a blank model."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ClashPolicyNet().to(device)
    for fname in CHECKPOINT_PRIORITY:
        p = ckpt_dir / fname
        if p.exists():
            ckpt = torch.load(p, map_location=device, weights_only=True)
            model.load_state_dict(ckpt["model_state_dict"])
            model.eval()
            return model, fname
    model.eval()
    return model, "untrained_blank"
