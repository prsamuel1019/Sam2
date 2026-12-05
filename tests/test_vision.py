"""Tests for OpenCV VisionStateExtractor, grayscale timeouts, and template matching."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from src.env.state_encoder import ARENA_H, ARENA_W, GRID_CHANNELS, NUM_TILES, SCALAR_DIM
from src.live.calibration import EmulatorCalibration, detect_playfield_rect
from src.live.vision_extractor import VisionStateExtractor

if TYPE_CHECKING:
    from pathlib import Path


def test_vision_extractor_on_synthetic_frame() -> None:
    """Verify elixir bar and friendly/enemy HP bar extraction on a synthetic frame."""
    extractor = VisionStateExtractor(EmulatorCalibration())
    frame = np.zeros((960, 540, 3), dtype=np.uint8)
    frame[int(0.945 * 960) : int(0.975 * 960), int(0.24 * 540) : int(0.59 * 540)] = (230, 50, 220)
    frame[600:606, 200:240] = (240, 120, 20)
    frame[300:306, 320:360] = (20, 30, 240)
    obs = extractor.frame_to_observation(frame)
    assert obs["grid"].shape == (GRID_CHANNELS, ARENA_H, ARENA_W)
    assert obs["scalars"].shape == (SCALAR_DIM,)
    assert obs["card_mask"].shape == (5,)
    assert obs["tile_mask"].shape == (5, NUM_TILES)
    assert 3.5 <= obs["elixir"] <= 6.5
    assert len(obs["units"]) >= 2


def test_grayscale_card_timeout_and_cooldown() -> None:
    """Verify vivid vs grayscale slot readiness and post-click cooldown locking."""
    calib = EmulatorCalibration()
    extractor = VisionStateExtractor(calib)
    frame = np.zeros((960, 540, 3), dtype=np.uint8)
    sx1, sy1, sx2, sy2 = [int(v * d) for v, d in zip(calib.hand_slots_norm[0], (540, 960, 540, 960), strict=True)]
    frame[sy1:sy2, sx1:sx2] = (30, 180, 240)
    for idx in (1, 2, 3):
        gx1, gy1, gx2, gy2 = [int(v * d) for v, d in zip(calib.hand_slots_norm[idx], (540, 960, 540, 960), strict=True)]
        frame[gy1:gy2, gx1:gx2] = (110, 110, 110)
    assert extractor.read_card_readiness(frame, now_ts=10.0) == [True, False, False, False]
    extractor.record_played_slot(0, now_ts=10.0, cooldown_s=1.8)
    assert extractor.read_card_readiness(frame, now_ts=10.5)[0] is False
    assert extractor.read_card_readiness(frame, now_ts=12.0)[0] is True


def test_template_save_and_match(tmp_path: Path) -> None:
    """Verify saving a slot template reloads and matches the same artwork slot."""
    calib = EmulatorCalibration()
    extractor = VisionStateExtractor(calib, template_dir=tmp_path)
    frame = np.zeros((960, 540, 3), dtype=np.uint8)
    sx1, sy1, sx2, sy2 = [int(v * d) for v, d in zip(calib.hand_slots_norm[0], (540, 960, 540, 960), strict=True)]
    frame[sy1:sy2, sx1:sx2] = (30, 180, 240)
    saved = extractor.save_slot_template(frame, 0, "Knight")
    assert saved.exists()
    assert "Knight" in extractor.templates
    assert extractor.extract_hand_cards(frame)[0] == "Knight"


def test_template_save_validation_errors(tmp_path: Path) -> None:
    """Verify invalid slot index, card name, or missing template_dir raise ValueError."""
    ext_no_dir = VisionStateExtractor(EmulatorCalibration(), template_dir=None)
    with pytest.raises(ValueError, match="template_dir"):
        ext_no_dir.save_slot_template(np.zeros((960, 540, 3), dtype=np.uint8), 0, "Knight")
    ext = VisionStateExtractor(EmulatorCalibration(), template_dir=tmp_path)
    with pytest.raises(ValueError, match="slot_idx"):
        ext.save_slot_template(np.zeros((960, 540, 3), dtype=np.uint8), 9, "Knight")
    with pytest.raises(ValueError, match="Unsupported card"):
        ext.save_slot_template(np.zeros((960, 540, 3), dtype=np.uint8), 0, "FakeCard")


def test_detect_playfield_rect_with_sidebar() -> None:
    """Verify detect_playfield_rect skips thin sidebars and locks onto shifted 9:16 playfields."""
    assert detect_playfield_rect(np.zeros((0, 0, 3), dtype=np.uint8)) == (0, 0, 0, 0)
    assert detect_playfield_rect(np.zeros((960, 1280, 3), dtype=np.uint8)) == (370, 0, 540, 960)
    frame = np.zeros((996, 954, 3), dtype=np.uint8)
    frame[100:900, 27:52] = 30
    frame[100:900, 241:801] = 80
    x0, y0, pw, ph = detect_playfield_rect(frame)
    assert (y0, pw, ph) == (0, 560, 996)
    assert 238 <= x0 <= 244
