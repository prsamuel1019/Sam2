"""Behavioral Cloning (Imitation Learning) trainer from blank weights."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from src.env.cr_sim import ClashRoyaleSimEnv
from src.env.state_encoder import ARENA_W, TowerSnapshot, UnitSnapshot, encode_observation
from src.model.policy_net import ClashPolicyNet
from src.train.heuristics import scripted_tactical_action


def import_jsonl_demos(jsonl_path: Path, out_npz_path: Path) -> Path:
    """
    Convert friend's recorded JSONL match logs into canonical .npz training tensors.

    Expected JSONL record fields per line:
      units: list[{team, x, y, hp, max_hp, is_flying?, is_ranged_or_splash?, targets_buildings?}]
      towers: list[{team, kind, x, y, hp, max_hp}]
      player_elixir: float
      time_remaining: float
      hand_cards: list[str] (4 card names)
      is_double_elixir: bool (optional)
      is_overtime: bool (optional)
      card_action: int (0..3 or 4 for WAIT)
      tile_x: int (0..17)
      tile_y: int (0..31)
    """
    grids, scalars, c_masks, t_masks, c_acts, t_acts = [], [], [], [], [], []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            units = [UnitSnapshot(**u) for u in rec.get("units", [])]
            towers = [TowerSnapshot(**t) for t in rec.get("towers", [])]
            grid, scal, cm, tm = encode_observation(
                units=units,
                towers=towers,
                player_elixir=float(rec["player_elixir"]),
                time_remaining=float(rec.get("time_remaining", 120.0)),
                hand_cards=list(rec["hand_cards"]),
                is_double_elixir=bool(rec.get("is_double_elixir", False)),
                is_overtime=bool(rec.get("is_overtime", False)),
            )
            card_act = int(rec["card_action"])
            tile_x = int(np.clip(rec.get("tile_x", 0), 0, ARENA_W - 1))
            tile_y = int(np.clip(rec.get("tile_y", 0), 0, 31))
            tile_act = tile_y * ARENA_W + tile_x

            # Keep only samples where recorded action respects current mask
            if not cm[card_act]:
                continue
            if card_act != 4 and not tm[card_act, tile_act]:
                continue

            grids.append(grid)
            scalars.append(scal)
            c_masks.append(cm)
            t_masks.append(tm)
            c_acts.append(card_act)
            t_acts.append(tile_act)

    if not grids:
        raise ValueError(f"No valid training samples found in {jsonl_path}")

    out_npz_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz_path,
        grid=np.stack(grids).astype(np.float32),
        scalars=np.stack(scalars).astype(np.float32),
        card_mask=np.stack(c_masks).astype(bool),
        tile_mask=np.stack(t_masks).astype(bool),
        card_action=np.array(c_acts, dtype=np.int64),
        tile_action=np.array(t_acts, dtype=np.int64),
    )
    print(f"Imported {len(grids)} samples -> {out_npz_path}")
    return out_npz_path


def generate_sim_demos(num_episodes: int, out_npz_path: Path, seed: int = 123) -> Path:
    """Generate clean imitation demonstrations using the scripted tactical baseline."""
    env = ClashRoyaleSimEnv(opponent_mode="curriculum", seed=seed)
    grids, scalars, c_masks, t_masks, c_acts, t_acts = [], [], [], [], [], []

    for ep in range(num_episodes):
        obs, _ = env.reset(seed=seed + ep)
        done = False
        while not done:
            c_act, t_act = scripted_tactical_action(env)
            # Downsample WAIT steps so dataset stays balanced between plays & patience
            if c_act != 4 or env.rng.random() < 0.25:
                grids.append(obs["grid"])
                scalars.append(obs["scalars"])
                c_masks.append(obs["card_mask"])
                t_masks.append(obs["tile_mask"])
                c_acts.append(c_act)
                t_acts.append(t_act)
            obs, _, term, trunc, _ = env.step((c_act, t_act))
            done = term or trunc

    out_npz_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz_path,
        grid=np.stack(grids).astype(np.float32),
        scalars=np.stack(scalars).astype(np.float32),
        card_mask=np.stack(c_masks).astype(bool),
        tile_mask=np.stack(t_masks).astype(bool),
        card_action=np.array(c_acts, dtype=np.int64),
        tile_action=np.array(t_acts, dtype=np.int64),
    )
    print(f"Generated {len(grids)} simulator demo samples across {num_episodes} matches -> {out_npz_path}")
    return out_npz_path


def load_demo_dataset(path: Path) -> TensorDataset:
    """Load behavior cloning demonstration samples from .npz or .jsonl files."""
    if path.suffix.lower() == ".jsonl":
        npz_path = path.with_suffix(".npz")
        import_jsonl_demos(path, npz_path)
        path = npz_path
    data = np.load(path)
    return TensorDataset(
        torch.from_numpy(data["grid"]),
        torch.from_numpy(data["scalars"]),
        torch.from_numpy(data["card_mask"]),
        torch.from_numpy(data["tile_mask"]),
        torch.from_numpy(data["card_action"]),
        torch.from_numpy(data["tile_action"]),
    )


def train_behavioral_cloning(
    data_path: Path,
    out_ckpt: Path,
    epochs: int = 20,
    batch_size: int = 128,
    lr: float = 3e-4,
    init_ckpt: Path | None = None,
) -> dict[str, list[float]]:
    """Train ClashPolicyNet with supervised behavioral cloning and save best checkpoint."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = load_demo_dataset(data_path)
    n_val = max(1, int(0.1 * len(dataset)))
    n_train = len(dataset) - n_val
    train_ds, val_ds = torch.utils.data.random_split(
        dataset, [n_train, n_val], generator=torch.Generator().manual_seed(42)
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = ClashPolicyNet().to(device)
    if init_ckpt is not None and init_ckpt.exists():
        ckpt = torch.load(init_ckpt, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"])
        print(f"Resumed BC weights from {init_ckpt}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    best_val_loss = float("inf")
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": [], "val_card_acc": []}

    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for grid, scal, cm, tm, c_act, t_act in train_loader:
            grid, scal = grid.to(device), scal.to(device)
            cm, tm = cm.to(device), tm.to(device)
            c_act, t_act = c_act.to(device), t_act.to(device)

            feat_map, joint = model.encode(grid, scal)
            c_logits = model.card_logits(joint, cm)
            card_loss = F.cross_entropy(c_logits, c_act)

            play_mask = c_act != 4
            if bool(play_mask.any()):
                t_logits = model.tile_logits(feat_map[play_mask], joint[play_mask], c_act[play_mask], tm[play_mask])
                tile_loss = F.cross_entropy(t_logits, t_act[play_mask])
            else:
                tile_loss = torch.tensor(0.0, device=device)

            loss = card_loss + tile_loss
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.item()) * len(grid)

        model.eval()
        val_loss = 0.0
        correct_cards = 0
        total_val = 0
        with torch.no_grad():
            for grid, scal, cm, tm, c_act, t_act in val_loader:
                grid, scal = grid.to(device), scal.to(device)
                cm, tm = cm.to(device), tm.to(device)
                c_act, t_act = c_act.to(device), t_act.to(device)

                feat_map, joint = model.encode(grid, scal)
                c_logits = model.card_logits(joint, cm)
                c_loss = F.cross_entropy(c_logits, c_act)
                play_mask = c_act != 4
                if bool(play_mask.any()):
                    t_logits = model.tile_logits(feat_map[play_mask], joint[play_mask], c_act[play_mask], tm[play_mask])
                    t_loss = F.cross_entropy(t_logits, t_act[play_mask])
                else:
                    t_loss = torch.tensor(0.0, device=device)

                val_loss += float((c_loss + t_loss).item()) * len(grid)
                correct_cards += int((c_logits.argmax(dim=-1) == c_act).sum().item())
                total_val += len(grid)

        avg_train = total_loss / max(n_train, 1)
        avg_val = val_loss / max(total_val, 1)
        val_acc = correct_cards / max(total_val, 1)
        history["train_loss"].append(avg_train)
        history["val_loss"].append(avg_val)
        history["val_card_acc"].append(val_acc)
        print(
            f"[BC Epoch {epoch:02d}/{epochs}] "
            f"train_loss={avg_train:.4f} val_loss={avg_val:.4f} val_card_acc={val_acc:.3f}"
        )

        if avg_val < best_val_loss:
            best_val_loss = avg_val
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "param_count": model.count_parameters(),
                    "epoch": epoch,
                    "val_loss": avg_val,
                    "val_card_acc": val_acc,
                },
                out_ckpt,
            )

    print(f"Saved best BC checkpoint -> {out_ckpt} (params={model.count_parameters():,})")
    return history


def main() -> None:
    """CLI entry point for generating simulator demos and training BC."""
    parser = argparse.ArgumentParser(description="Train from-scratch Clash Royale policy via Behavioral Cloning")
    parser.add_argument("--data", type=Path, default=Path("data/demos.npz"))
    parser.add_argument(
        "--generate-sim-demos",
        type=int,
        default=0,
        help="If >0, generate N simulated expert episodes first",
    )
    parser.add_argument("--out-ckpt", type=Path, default=Path("checkpoints/bc_best.pt"))
    parser.add_argument("--init-ckpt", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    args = parser.parse_args()

    if args.generate_sim_demos > 0:
        generate_sim_demos(args.generate_sim_demos, args.data)

    train_behavioral_cloning(
        data_path=args.data,
        out_ckpt=args.out_ckpt,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        init_ckpt=args.init_ckpt,
    )


if __name__ == "__main__":
    main()
