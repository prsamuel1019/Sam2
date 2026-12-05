"""Behavioral Cloning (Imitation Learning) trainer from blank weights."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from src.dashboard.model_loader import verify_checkpoint_sha256
from src.model.policy_net import ClashPolicyNet
from src.spec import WAIT_ACTION
from src.train.bc_data import (
    BCConfig,
    generate_sim_demos,
    import_jsonl_demos,
    load_demo_dataset,
    make_loaders,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from torch.utils.data import DataLoader

logger = logging.getLogger(__name__)
WEIGHT_DECAY: float = 1e-4
GRAD_CLIP_NORM: float = 1.0

__all__ = [
    "BCConfig",
    "generate_sim_demos",
    "import_jsonl_demos",
    "load_demo_dataset",
    "run_bc",
    "train_behavioral_cloning",
]


def _batch_losses(
    model: ClashPolicyNet,
    batch: tuple[torch.Tensor, ...],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Compute BC cross-entropy loss and card accuracy count for one batch."""
    grid, scal, cm, tm, c_act, t_act = (t.to(device) for t in batch)
    feat_map, joint = model.encode(grid, scal)
    c_logits = model.card_logits(joint, cm)
    card_loss = F.cross_entropy(c_logits, c_act)
    play_mask = c_act != WAIT_ACTION
    if bool(play_mask.any()):
        t_logits = model.tile_logits(feat_map[play_mask], joint[play_mask], c_act[play_mask], tm[play_mask])
        tile_loss = F.cross_entropy(t_logits, t_act[play_mask])
    else:
        tile_loss = torch.tensor(0.0, device=device)
    correct = int((c_logits.argmax(dim=-1) == c_act).sum().item())
    return card_loss + tile_loss, c_logits, correct


def train_epoch(
    model: ClashPolicyNet,
    loader: DataLoader[tuple[torch.Tensor, ...]],
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    n_train: int,
) -> float:
    """Run one supervised training epoch and return mean training loss."""
    model.train()
    total_loss = 0.0
    for batch in loader:
        loss, _, _ = _batch_losses(model, batch, device)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
        optimizer.step()
        total_loss += float(loss.item()) * len(batch[0])
    return total_loss / max(n_train, 1)


def evaluate_epoch(
    model: ClashPolicyNet,
    loader: DataLoader[tuple[torch.Tensor, ...]],
    device: torch.device,
) -> tuple[float, float]:
    """Evaluate BC validation loss and card classification accuracy."""
    model.eval()
    val_loss, correct_cards, total_val = 0.0, 0, 0
    with torch.no_grad():
        for batch in loader:
            loss, _, correct = _batch_losses(model, batch, device)
            val_loss += float(loss.item()) * len(batch[0])
            correct_cards += correct
            total_val += len(batch[0])
    return val_loss / max(total_val, 1), correct_cards / max(total_val, 1)


def save_best(
    model: ClashPolicyNet,
    out_ckpt: Path,
    epoch: int,
    val_loss: float,
    val_acc: float,
) -> None:
    """Save best behavioral cloning checkpoint payload."""
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "param_count": model.count_parameters(),
            "epoch": epoch,
            "val_loss": val_loss,
            "val_card_acc": val_acc,
        },
        out_ckpt,
    )


def run_bc(config: BCConfig) -> dict[str, list[float]]:
    """Train ClashPolicyNet with supervised behavioral cloning and save best checkpoint."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, val_loader, n_train = make_loaders(config.data_path, config.batch_size)
    model = ClashPolicyNet().to(device)
    if config.init_ckpt is not None and config.init_ckpt.exists():
        verify_checkpoint_sha256(config.init_ckpt)
        ckpt = torch.load(config.init_ckpt, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"])

    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=WEIGHT_DECAY)
    best_val_loss = float("inf")
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": [], "val_card_acc": []}

    for epoch in range(1, config.epochs + 1):
        avg_train = train_epoch(model, train_loader, optimizer, device, n_train)
        avg_val, val_acc = evaluate_epoch(model, val_loader, device)
        history["train_loss"].append(avg_train)
        history["val_loss"].append(avg_val)
        history["val_card_acc"].append(val_acc)
        logger.info(
            "[BC Epoch %02d/%d] train_loss=%.4f val_loss=%.4f val_card_acc=%.3f",
            epoch,
            config.epochs,
            avg_train,
            avg_val,
            val_acc,
        )
        if avg_val < best_val_loss:
            best_val_loss = avg_val
            save_best(model, config.out_ckpt, epoch, avg_val, val_acc)
    return history


def train_behavioral_cloning(config: BCConfig) -> dict[str, list[float]]:
    """Train ClashPolicyNet with supervised behavioral cloning and save best checkpoint."""
    return run_bc(config)


def build_parser() -> argparse.ArgumentParser:
    """Build argument parser for behavioral cloning CLI with BCConfig defaults."""
    defaults = BCConfig(data_path=Path("data/demos.npz"), out_ckpt=Path("checkpoints/bc_best.pt"))
    parser = argparse.ArgumentParser(description="Train from-scratch Clash Royale policy via Behavioral Cloning")
    parser.add_argument("--data", type=Path, default=defaults.data_path)
    parser.add_argument("--generate-sim-demos", type=int, default=0, help="If >0, generate N simulated expert episodes")
    parser.add_argument("--out-ckpt", type=Path, default=defaults.out_ckpt)
    parser.add_argument("--init-ckpt", type=Path, default=defaults.init_ckpt)
    parser.add_argument("--epochs", type=int, default=defaults.epochs)
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--lr", type=float, default=defaults.lr)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for generating simulator demos and training BC."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    if args.generate_sim_demos > 0:
        generate_sim_demos(args.generate_sim_demos, args.data)
    run_bc(
        BCConfig(
            data_path=args.data,
            out_ckpt=args.out_ckpt,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            init_ckpt=args.init_ckpt,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
