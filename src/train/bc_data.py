"""Behavioral Cloning configuration, dataset conversion, and demo generation."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.env.sim import ClashRoyaleSimEnv
from src.env.state_encoder import (
    ObservationInput,
    TowerSnapshot,
    UnitSnapshot,
    encode_observation,
)
from src.spec import ARENA_H, ARENA_W, WAIT_ACTION
from src.train.heuristics import scripted_tactical_action

if TYPE_CHECKING:
    from pathlib import Path

logger = logging.getLogger(__name__)
WAIT_KEEP_PROB: float = 0.25
VAL_SPLIT: float = 0.1
SPLIT_SEED: int = 42


@dataclass(frozen=True)
class BCConfig:
    """Hyper-parameters and paths for Behavioral Cloning training."""

    data_path: Path
    out_ckpt: Path
    epochs: int = 20
    batch_size: int = 128
    lr: float = 3e-4
    init_ckpt: Path | None = None


def _save_npz(
    out_npz_path: Path,
    buffers: tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], list[np.ndarray], list[int], list[int]],
) -> None:
    """Compress and write demonstration arrays to .npz file."""
    grids, scalars, c_masks, t_masks, c_acts, t_acts = buffers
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


def _parse_jsonl_record(
    line: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int] | None:
    """Parse one JSONL match step into encoded tensors if action is legal."""
    rec = json.loads(line)
    units = [UnitSnapshot(**u) for u in rec.get("units", [])]
    towers = [TowerSnapshot(**t) for t in rec.get("towers", [])]
    grid, scal, cm, tm = encode_observation(
        ObservationInput(
            units=units,
            towers=towers,
            player_elixir=float(rec["player_elixir"]),
            time_remaining=float(rec.get("time_remaining", 120.0)),
            hand_cards=list(rec["hand_cards"]),
            is_double_elixir=bool(rec.get("is_double_elixir", False)),
            is_overtime=bool(rec.get("is_overtime", False)),
        )
    )
    card_act = int(rec["card_action"])
    tile_x = int(np.clip(rec.get("tile_x", 0), 0, ARENA_W - 1))
    tile_y = int(np.clip(rec.get("tile_y", 0), 0, ARENA_H - 1))
    tile_act = tile_y * ARENA_W + tile_x
    if not cm[card_act] or (card_act != WAIT_ACTION and not tm[card_act, tile_act]):
        return None
    return grid, scal, cm, tm, card_act, tile_act


def import_jsonl_demos(jsonl_path: Path, out_npz_path: Path) -> Path:
    """Convert recorded JSONL match logs into canonical .npz training tensors."""
    grids, scalars, c_masks, t_masks, c_acts, t_acts = [], [], [], [], [], []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            parsed = _parse_jsonl_record(line)
            if parsed is None:
                continue
            g, s, cm, tm, ca, ta = parsed
            grids.append(g)
            scalars.append(s)
            c_masks.append(cm)
            t_masks.append(tm)
            c_acts.append(ca)
            t_acts.append(ta)

    if not grids:
        raise ValueError(f"No valid training samples found in {jsonl_path}")
    _save_npz(out_npz_path, (grids, scalars, c_masks, t_masks, c_acts, t_acts))
    logger.info("Imported %d samples -> %s", len(grids), out_npz_path)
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
            if c_act != WAIT_ACTION or env.rng.random() < WAIT_KEEP_PROB:
                grids.append(obs["grid"])
                scalars.append(obs["scalars"])
                c_masks.append(obs["card_mask"])
                t_masks.append(obs["tile_mask"])
                c_acts.append(c_act)
                t_acts.append(t_act)
            obs, _, term, trunc, _ = env.step((c_act, t_act))
            done = term or trunc

    _save_npz(out_npz_path, (grids, scalars, c_masks, t_masks, c_acts, t_acts))
    logger.info("Generated %d simulator demo samples across %d matches -> %s", len(grids), num_episodes, out_npz_path)
    return out_npz_path


def load_demo_dataset(path: Path) -> TensorDataset:
    """Load behavior cloning demonstration samples from .npz or .jsonl files."""
    if path.suffix.lower() == ".jsonl":
        path = import_jsonl_demos(path, path.with_suffix(".npz"))
    data = np.load(path)
    return TensorDataset(
        torch.from_numpy(data["grid"]),
        torch.from_numpy(data["scalars"]),
        torch.from_numpy(data["card_mask"]),
        torch.from_numpy(data["tile_mask"]),
        torch.from_numpy(data["card_action"]),
        torch.from_numpy(data["tile_action"]),
    )


def make_loaders(
    data_path: Path, batch_size: int
) -> tuple[DataLoader[tuple[torch.Tensor, ...]], DataLoader[tuple[torch.Tensor, ...]], int]:
    """Load demonstrations and split into training and validation DataLoaders."""
    dataset = load_demo_dataset(data_path)
    n_val = max(1, int(VAL_SPLIT * len(dataset)))
    n_train = len(dataset) - n_val
    train_ds, val_ds = torch.utils.data.random_split(
        dataset, [n_train, n_val], generator=torch.Generator().manual_seed(SPLIT_SEED)
    )
    return DataLoader(train_ds, batch_size=batch_size, shuffle=True), DataLoader(val_ds, batch_size=batch_size), n_train
