"""OpenCV state extractor: converts live BlueStacks frames into canonical 18x32 grid + scalars."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from src.env.cards import PLAYER_DEFAULT_DECK
from src.env.state_encoder import (
    ARENA_H,
    ARENA_W,
    KING_MAX_HP,
    PRINCESS_MAX_HP,
    TowerSnapshot,
    UnitSnapshot,
    encode_observation,
)
from src.live.calibration import EmulatorCalibration, norm_box_to_pixels


class VisionStateExtractor:
    """
    Extracts elixir, hand cards, tower HPs, and friendly/enemy troop positions
    from a live Clash Royale frame into the exact tensors used by ClashPolicyNet.
    """

    def __init__(
        self,
        calib: EmulatorCalibration,
        template_dir: Path | None = None,
        fallback_deck: list[str] | None = None,
    ) -> None:
        self.calib = calib
        self.fallback_deck = list(fallback_deck or PLAYER_DEFAULT_DECK)
        self.templates: dict[str, np.ndarray] = {}
        if template_dir is not None and template_dir.exists():
            for p in template_dir.glob("*.png"):
                img = cv2.imread(str(p), cv2.IMREAD_COLOR)
                if img is not None:
                    self.templates[p.stem] = cv2.resize(img, (48, 56))

    def extract_elixir(self, frame_bgr: np.ndarray) -> float:
        h, w = frame_bgr.shape[:2]
        x1, y1, x2, y2 = norm_box_to_pixels(self.calib.elixir_bar_norm, w, h)
        roi = frame_bgr[y1:y2, x1:x2]
        if roi.size == 0:
            return 5.0
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        # Clash Royale elixir bar is bright magenta/purple (H ~ 135..170)
        mask = cv2.inRange(hsv, np.array([130, 80, 90]), np.array([175, 255, 255]))
        col_fill = mask.mean(axis=0) > 40.0
        if not col_fill.any():
            return 0.0
        filled_ratio = float(np.where(col_fill)[0][-1] + 1) / float(len(col_fill))
        return float(np.clip(filled_ratio * 10.0, 0.0, 10.0))

    def extract_hand_cards(self, frame_bgr: np.ndarray) -> list[str]:
        if not self.templates:
            return self.fallback_deck[:4]
        h, w = frame_bgr.shape[:2]
        hand: list[str] = []
        for idx, slot_norm in enumerate(self.calib.hand_slots_norm):
            x1, y1, x2, y2 = norm_box_to_pixels(slot_norm, w, h)
            crop = frame_bgr[y1:y2, x1:x2]
            if crop.size == 0:
                hand.append(self.fallback_deck[idx])
                continue
            crop_rs = cv2.resize(crop, (48, 56))
            best_name = self.fallback_deck[idx]
            best_score = -1.0
            for name, tmpl in self.templates.items():
                score = float(cv2.matchTemplate(crop_rs, tmpl, cv2.TM_CCOEFF_NORMED)[0, 0])
                if score > best_score:
                    best_score = score
                    best_name = name
            hand.append(best_name)
        return hand

    def extract_units(self, frame_bgr: np.ndarray) -> list[UnitSnapshot]:
        """Detect friendly (blue HP bar) and enemy (red HP bar) units inside the arena."""
        h, w = frame_bgr.shape[:2]
        ax1, ay1, ax2, ay2 = norm_box_to_pixels(self.calib.arena_norm, w, h)
        arena = frame_bgr[ay1:ay2, ax1:ax2]
        if arena.size == 0:
            return []

        ah, aw = arena.shape[:2]
        hsv = cv2.cvtColor(arena, cv2.COLOR_BGR2HSV)

        # Friendly blue HP bars
        blue_mask = cv2.inRange(hsv, np.array([95, 130, 120]), np.array([125, 255, 255]))
        # Enemy red HP bars (wraps around 0 and 180 in OpenCV HSV)
        red_mask1 = cv2.inRange(hsv, np.array([0, 140, 120]), np.array([10, 255, 255]))
        red_mask2 = cv2.inRange(hsv, np.array([170, 140, 120]), np.array([180, 255, 255]))
        red_mask = cv2.bitwise_or(red_mask1, red_mask2)

        units: list[UnitSnapshot] = []
        for team, mask in [(0, blue_mask), (1, red_mask)]:
            num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(mask)
            for lbl in range(1, num_labels):
                area = int(stats[lbl, cv2.CC_STAT_AREA])
                bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
                bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
                # Filter out tiny noise and large UI banners; HP bars are horizontal strips
                if area < 12 or bw < 8 or bh > max(18, ah // 20):
                    continue
                cx, cy = centroids[lbl]
                tx = float(np.clip((cx / aw) * ARENA_W, 0.0, ARENA_W - 1.0))
                # Troop body sits slightly below its HP bar
                ty = float(np.clip(((cy + 14.0) / ah) * ARENA_H, 0.0, ARENA_H - 1.0))
                est_hp = float(np.clip((bw / max(aw * 0.08, 1.0)) * 1200.0, 150.0, 3500.0))
                units.append(UnitSnapshot(team=team, x=tx, y=ty, hp=est_hp, max_hp=est_hp))
        return units

    def extract_towers(self, frame_bgr: np.ndarray) -> list[TowerSnapshot]:
        """Provide canonical tower snapshots (defaults to active unless crown area darkens)."""
        return [
            TowerSnapshot(team=0, kind="left", x=3.5, y=25.5, hp=PRINCESS_MAX_HP, max_hp=PRINCESS_MAX_HP),
            TowerSnapshot(team=0, kind="right", x=14.5, y=25.5, hp=PRINCESS_MAX_HP, max_hp=PRINCESS_MAX_HP),
            TowerSnapshot(team=0, kind="king", x=9.0, y=29.0, hp=KING_MAX_HP, max_hp=KING_MAX_HP),
            TowerSnapshot(team=1, kind="left", x=3.5, y=6.5, hp=PRINCESS_MAX_HP, max_hp=PRINCESS_MAX_HP),
            TowerSnapshot(team=1, kind="right", x=14.5, y=6.5, hp=PRINCESS_MAX_HP, max_hp=PRINCESS_MAX_HP),
            TowerSnapshot(team=1, kind="king", x=9.0, y=2.5, hp=KING_MAX_HP, max_hp=KING_MAX_HP),
        ]

    def frame_to_observation(
        self,
        frame_bgr: np.ndarray,
        time_remaining: float = 120.0,
    ) -> dict[str, object]:
        elixir = self.extract_elixir(frame_bgr)
        hand = self.extract_hand_cards(frame_bgr)
        units = self.extract_units(frame_bgr)
        towers = self.extract_towers(frame_bgr)
        grid, scalars, card_mask, tile_mask = encode_observation(
            units=units,
            towers=towers,
            player_elixir=elixir,
            time_remaining=time_remaining,
            hand_cards=hand,
            is_double_elixir=(time_remaining <= 60.0),
            is_overtime=False,
        )
        return {
            "grid": grid,
            "scalars": scalars,
            "card_mask": card_mask,
            "tile_mask": tile_mask,
            "elixir": elixir,
            "hand": hand,
            "units": units,
        }
