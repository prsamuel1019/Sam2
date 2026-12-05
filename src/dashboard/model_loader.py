"""Checkpoint discovery, SHA-256 integrity verification, and loading."""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from src.model.policy_net import ClashPolicyNet

if TYPE_CHECKING:
    from pathlib import Path

logger = logging.getLogger(__name__)
CHECKPOINT_PRIORITY: tuple[str, ...] = ("ppo_best.pt", "ppo_latest.pt", "bc_best.pt")
MAX_CACHE_SIZE: int = 4
SHA_LINE_FIELDS: int = 2


@dataclass(frozen=True)
class ModelBundle:
    """Loaded policy network paired with checkpoint name, device, and parameter count."""

    model: ClashPolicyNet
    ckpt_name: str
    device: torch.device
    param_count: int


_MODEL_CACHE: dict[tuple[Path, str, int], ModelBundle] = {}


def _expected_sha256(sums_path: Path, filename: str) -> str | None:
    """Return expected lowercase SHA-256 hex digest for filename from SHA256SUMS."""
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) == SHA_LINE_FIELDS and parts[1].lstrip("*") == filename:
            return parts[0].lower()
    return None


def verify_checkpoint_sha256(ckpt_path: Path) -> None:
    """Verify ckpt_path against checkpoints/SHA256SUMS if present and listed."""
    sums_path = ckpt_path.parent / "SHA256SUMS"
    if not sums_path.exists():
        return
    expected = _expected_sha256(sums_path, ckpt_path.name)
    if expected is None:
        logger.warning("Checkpoint %s not listed in SHA256SUMS -- skipping integrity check", ckpt_path.name)
        return
    digest = hashlib.sha256(ckpt_path.read_bytes()).hexdigest().lower()
    if digest != expected:
        raise ValueError(f"Checkpoint integrity mismatch for {ckpt_path.name}")


def _load_cached_or_verify(ckpt_path: Path, fname: str, device: torch.device) -> ModelBundle:
    """Load verified checkpoint from bounded cache or disk."""
    cache_key = (ckpt_path.resolve(), fname, ckpt_path.stat().st_mtime_ns)
    cached = _MODEL_CACHE.get(cache_key)
    if cached is not None:
        return cached
    verify_checkpoint_sha256(ckpt_path)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model = ClashPolicyNet().to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    bundle = ModelBundle(model=model, ckpt_name=fname, device=device, param_count=model.count_parameters())
    if len(_MODEL_CACHE) >= MAX_CACHE_SIZE:
        _MODEL_CACHE.pop(next(iter(_MODEL_CACHE)))
    _MODEL_CACHE[cache_key] = bundle
    return bundle


def load_best_model(ckpt_dir: Path) -> ModelBundle:
    """Load the highest-priority verified policy checkpoint or initialize a blank model."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for fname in CHECKPOINT_PRIORITY:
        p = ckpt_dir / fname
        if p.exists():
            return _load_cached_or_verify(p, fname, device)
    model = ClashPolicyNet().to(device)
    model.eval()
    return ModelBundle(model=model, ckpt_name="untrained_blank", device=device, param_count=model.count_parameters())
