"""Checkpoint discovery, SHA-256 integrity verification, and loading."""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path

import torch

from src.model.policy_net import ClashPolicyNet

logger = logging.getLogger(__name__)
CHECKPOINT_PRIORITY: tuple[str, ...] = ("ppo_best.pt", "ppo_latest.pt", "bc_best.pt")
MAX_CACHE_SIZE: int = 4
_MODEL_CACHE: dict[tuple[Path, str, int], ClashPolicyNet] = {}


def verify_checkpoint_sha256(ckpt_path: Path) -> None:
    """Verify ckpt_path against checkpoints/SHA256SUMS if present and listed."""
    sums_path = ckpt_path.parent / "SHA256SUMS"
    if not sums_path.exists():
        return
    expected: str | None = None
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) == 2 and parts[1].lstrip("*") == ckpt_path.name:
            expected = parts[0].lower()
            break
    if expected is None:
        logger.warning("Checkpoint %s not listed in SHA256SUMS — skipping integrity check", ckpt_path.name)
        return
    digest = hashlib.sha256(ckpt_path.read_bytes()).hexdigest().lower()
    if digest != expected:
        raise ValueError(f"Checkpoint integrity mismatch for {ckpt_path.name}")


def load_best_model(ckpt_dir: Path) -> tuple[ClashPolicyNet, str]:
    """Load the highest-priority verified policy checkpoint or initialize a blank model."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ClashPolicyNet().to(device)
    for fname in CHECKPOINT_PRIORITY:
        p = ckpt_dir / fname
        if p.exists():
            cache_key = (p.resolve(), fname, p.stat().st_mtime_ns)
            cached = _MODEL_CACHE.get(cache_key)
            if cached is not None:
                return cached, fname
            verify_checkpoint_sha256(p)
            ckpt = torch.load(p, map_location=device, weights_only=True)
            model.load_state_dict(ckpt["model_state_dict"])
            model.eval()
            if len(_MODEL_CACHE) >= MAX_CACHE_SIZE:
                _MODEL_CACHE.pop(next(iter(_MODEL_CACHE)))
            _MODEL_CACHE[cache_key] = model
            return model, fname
    model.eval()
    return model, "untrained_blank"
