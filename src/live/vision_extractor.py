"""OpenCV state extractor: converts live Clash Royale playfields into canonical 18x32 grid + scalars."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from src.env.cards import PLAYER_DEFAULT_DECK, get_card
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
    Extracts elixir, live tower HPs, card readiness, card identities (via templates or deck cycle),
    and friendly/enemy troop positions from a live Clash Royale playfield.
    """

    def __init__(
        self,
        calib: EmulatorCalibration,
        template_dir: Path | None = None,
        deck: list[str] | None = None,
    ) -> None:
        self.calib = calib
        self.deck = list(deck or PLAYER_DEFAULT_DECK)
        self.hand = self.deck[:4]
        self.cycle_queue = self.deck[4:]
        self.templates: dict[str, np.ndarray] = {}
        if template_dir is not None and template_dir.exists():
            for p in template_dir.glob("*.png"):
                img = cv2.imread(str(p), cv2.IMREAD_COLOR)
                if img is not None:
                    self.templates[p.stem] = cv2.resize(img, (48, 56))

    def set_deck(self, deck_cards: list[str]) -> None:
        valid = [c for c in deck_cards if c]
        if len(valid) >= 4:
            self.deck = valid[:8]
            self.hand = self.deck[:4]
            self.cycle_queue = self.deck[4:] if len(self.deck) > 4 else list(self.deck[:4])

    def record_played_slot(self, slot: int) -> None:
        """Advance tracked 8-card cycle when a slot is played live."""
        if 0 <= slot < len(self.hand) and self.cycle_queue:
            played = self.hand[slot]
            self.cycle_queue.append(played)
            self.hand[slot] = self.cycle_queue.pop(0)

    def extract_elixir(self, frame_bgr: np.ndarray) -> float:
        h, w = frame_bgr.shape[:2]
        x1, y1, x2, y2 = norm_box_to_pixels(self.calib.elixir_bar_norm, w, h)
        roi = frame_bgr[y1:y2, x1:x2]
        if roi.size == 0:
            return 5.0
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, np.array([130, 80, 90]), np.array([175, 255, 255]))
        col_fill = mask.mean(axis=0) > 40.0
        if not col_fill.any():
            return 0.0
        filled_ratio = float(np.where(col_fill)[0][-1] + 1) / float(len(col_fill))
        return float(np.clip(filled_ratio * 10.0, 0.0, 10.0))

    def read_card_readiness(self, frame_bgr: np.ndarray) -> list[bool]:
        """Detect which of the 4 card slots on screen are colored/playable vs grayed-out."""
        h, w = frame_bgr.shape[:2]
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        ready: list[bool] = []
        for slot_norm in self.calib.hand_slots_norm:
            x1, y1, x2, y2 = norm_box_to_pixels(slot_norm, w, h)
            patch = hsv[y1:y2, x1:x2]
            if patch.size == 0:
                ready.append(False)
                continue
            mean_sat = float(patch[:, :, 1].mean())
            mean_val = float(patch[:, :, 2].mean())
            ready.append(mean_sat >= 50.0 and mean_val >= 82.0)
        return ready

    def extract_hand_cards(self, frame_bgr: np.ndarray) -> list[str]:
        if not self.templates:
            return list(self.hand)
        h, w = frame_bgr.shape[:2]
        hand: list[str] = []
        for idx, slot_norm in enumerate(self.calib.hand_slots_norm):
            x1, y1, x2, y2 = norm_box_to_pixels(slot_norm, w, h)
            crop = frame_bgr[y1:y2, x1:x2]
            if crop.size == 0:
                hand.append(self.hand[idx])
                continue
            crop_rs = cv2.resize(crop, (48, 56))
            best_name = self.hand[idx]
            best_score = 0.35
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

        # High-saturation/value HP bar thresholds to ignore lane carpets and spell flashes
        blue_mask = cv2.inRange(hsv, np.array([96, 175, 185]), np.array([116, 255, 255]))
        red_mask1 = cv2.inRange(hsv, np.array([0, 180, 180]), np.array([8, 255, 255]))
        red_mask2 = cv2.inRange(hsv, np.array([172, 180, 180]), np.array([180, 255, 255]))
        red_mask = cv2.bitwise_or(red_mask1, red_mask2)

        units: list[UnitSnapshot] = []
        for team, mask in [(0, blue_mask), (1, red_mask)]:
            num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(mask)
            for lbl in range(1, num_labels):
                area = int(stats[lbl, cv2.CC_STAT_AREA])
                bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
                bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
                if area < 20 or bw < 10 or bh > max(16, ah // 24) or bw < 2.0 * max(bh, 1):
                    continue
                cx, cy = centroids[lbl]
                tx = float(np.clip((cx / aw) * ARENA_W, 0.0, ARENA_W - 1.0))
                ty = float(np.clip(((cy + 14.0) / ah) * ARENA_H, 0.0, ARENA_H - 1.0))
                est_hp = float(np.clip((bw / max(aw * 0.08, 1.0)) * 1200.0, 150.0, 3500.0))
                units.append(UnitSnapshot(team=team, x=tx, y=ty, hp=est_hp, max_hp=est_hp))
        return units

    def extract_towers(self, frame_bgr: np.ndarray) -> list[TowerSnapshot]:
        """Read Princess Tower HP bar fill ratios from the live arena frame."""
        h, w = frame_bgr.shape[:2]
        ax1, ay1, ax2, ay2 = norm_box_to_pixels(self.calib.arena_norm, w, h)
        arena = frame_bgr[ay1:ay2, ax1:ax2]
        towers = {
            (0, "left"): TowerSnapshot(team=0, kind="left", x=3.5, y=25.5, hp=PRINCESS_MAX_HP, max_hp=PRINCESS_MAX_HP),
            (0, "right"): TowerSnapshot(team=0, kind="right", x=14.5, y=25.5, hp=PRINCESS_MAX_HP, max_hp=PRINCESS_MAX_HP),
            (0, "king"): TowerSnapshot(team=0, kind="king", x=9.0, y=29.0, hp=KING_MAX_HP, max_hp=KING_MAX_HP),
            (1, "left"): TowerSnapshot(team=1, kind="left", x=3.5, y=6.5, hp=PRINCESS_MAX_HP, max_hp=PRINCESS_MAX_HP),
            (1, "right"): TowerSnapshot(team=1, kind="right", x=14.5, y=6.5, hp=PRINCESS_MAX_HP, max_hp=PRINCESS_MAX_HP),
            (1, "king"): TowerSnapshot(team=1, kind="king", x=9.0, y=2.5, hp=KING_MAX_HP, max_hp=KING_MAX_HP),
        }
        if arena.size == 0:
            return list(towers.values())

        ah, aw = arena.shape[:2]
        hsv = cv2.cvtColor(arena, cv2.COLOR_BGR2HSV)
        boxes = {
            (1, "left"): (2.0, 5.8, 3.0, 5.2),
            (1, "right"): (12.4, 16.4, 3.0, 5.2),
            (0, "left"): (2.0, 5.8, 22.8, 25.4),
            (0, "right"): (12.4, 16.4, 22.8, 25.4),
        }
        for (team, kind), (gx1, gx2, gy1, gy2) in boxes.items():
            px1, px2 = int((gx1 / ARENA_W) * aw), int((gx2 / ARENA_W) * aw)
            py1, py2 = int((gy1 / ARENA_H) * ah), int((gy2 / ARENA_H) * ah)
            roi = hsv[max(0, py1) : min(ah, py2), max(0, px1) : min(aw, px2)]
            if roi.size == 0:
                continue
            if team == 1:
                m1 = cv2.inRange(roi, np.array([0, 140, 130]), np.array([8, 255, 255]))
                m2 = cv2.inRange(roi, np.array([166, 140, 130]), np.array([180, 255, 255]))
                mask = cv2.bitwise_or(m1, m2)
            else:
                mask = cv2.inRange(roi, np.array([96, 140, 130]), np.array([118, 255, 255]))
            fill = float((mask.max(axis=0) > 0).mean())
            if fill > 0.05:
                pct = max(0.08, min(1.0, fill / 0.85))
                towers[(team, kind)].hp = round(PRINCESS_MAX_HP * pct, 1)
        return list(towers.values())

    def frame_to_observation(
        self,
        frame_bgr: np.ndarray,
        time_remaining: float = 120.0,
    ) -> dict[str, object]:
        elixir = self.extract_elixir(frame_bgr)
        hand = self.extract_hand_cards(frame_bgr)
        ready = self.read_card_readiness(frame_bgr)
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
        # Combine elixir check with live visual card readiness so grayed-out cards are never clicked
        for i in range(4):
            if i < len(ready) and not ready[i]:
                card_mask[i] = False
            elif i < len(hand) and elixir + 1e-6 >= get_card(hand[i])["elixir"]:
                card_mask[i] = True

        return {
            "grid": grid,
            "scalars": scalars,
            "card_mask": card_mask,
            "tile_mask": tile_mask,
            "elixir": elixir,
            "hand": hand,
            "ready": ready,
            "units": units,
            "towers": towers,
        }
