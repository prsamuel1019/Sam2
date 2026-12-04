"""OpenCV state extractor: converts live Clash Royale playfields into canonical 18x32 grid + scalars."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.env.cards import CARD_DB, PLAYER_DEFAULT_DECK, get_card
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

_SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9 ._'-]{1,40}$")


class VisionStateExtractor:
    """
    Extracts elixir, live tower HPs, grayscale timeout/readiness per card slot,
    card identities (via OpenCV template + color histogram matching), and
    friendly/enemy troop positions from a live Clash Royale playfield.
    """

    def __init__(
        self,
        calib: EmulatorCalibration,
        template_dir: Path | None = None,
        deck: list[str] | None = None,
    ) -> None:
        """Initialize OpenCV card template matchers, deck state, and slot cooldowns."""
        self.calib = calib
        self.template_dir = template_dir
        self.deck = list(deck or PLAYER_DEFAULT_DECK)
        self.hand = self.deck[:4]
        self.cycle_queue = self.deck[4:]
        self.templates: dict[str, np.ndarray] = {}
        self.template_hists: dict[str, np.ndarray] = {}
        self.slot_cooldown_until: list[float] = [0.0, 0.0, 0.0, 0.0]
        self.reload_templates()

    def reload_templates(self) -> None:
        """Load all saved card PNG templates and compute HSV color histograms."""
        self.templates.clear()
        self.template_hists.clear()
        if self.template_dir is not None and self.template_dir.exists():
            for p in self.template_dir.glob("*.png"):
                img = cv2.imread(str(p), cv2.IMREAD_COLOR)
                if img is not None:
                    rs = cv2.resize(img, (48, 56))
                    self.templates[p.stem] = rs
                    hsv = cv2.cvtColor(rs, cv2.COLOR_BGR2HSV)
                    hist = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256])
                    cv2.normalize(hist, hist)
                    self.template_hists[p.stem] = hist

    def save_slot_template(self, frame_bgr: np.ndarray, slot_idx: int, card_name: str) -> Path:
        """Capture the interior artwork of slot_idx (0..3) and save as a template for card_name."""
        if self.template_dir is None:
            raise ValueError("template_dir is not configured")
        if slot_idx not in (0, 1, 2, 3):
            raise ValueError("slot_idx must be 0..3")
        if card_name not in CARD_DB or not _SAFE_NAME_RE.match(card_name):
            raise ValueError(f"Unsupported card name: {card_name}")

        crop = self._crop_slot_artwork(frame_bgr, slot_idx)
        if crop.size == 0:
            raise ValueError("Empty frame crop for card slot")
        self.template_dir.mkdir(parents=True, exist_ok=True)
        out_path = self.template_dir / f"{card_name}.png"
        cv2.imwrite(str(out_path), cv2.resize(crop, (48, 56)))
        self.reload_templates()
        return out_path

    def set_deck(self, deck_cards: list[str]) -> None:
        """Update the active 8-card deck and reset hand tracking."""
        valid = [c for c in deck_cards if c in CARD_DB]
        if len(valid) >= 4:
            self.deck = valid[:8]
            self.hand = self.deck[:4]
            self.cycle_queue = self.deck[4:] if len(self.deck) > 4 else list(self.deck[:4])

    def record_played_slot(self, slot: int, now_ts: float | None = None, cooldown_s: float = 1.8) -> None:
        """Mark slot in post-deploy cooldown and advance fallback 8-card cycle."""
        import time

        ts = time.perf_counter() if now_ts is None else now_ts
        if 0 <= slot < 4:
            self.slot_cooldown_until[slot] = ts + cooldown_s
        if 0 <= slot < len(self.hand) and self.cycle_queue:
            played = self.hand[slot]
            self.cycle_queue.append(played)
            self.hand[slot] = self.cycle_queue.pop(0)

    def _crop_slot_artwork(self, frame_bgr: np.ndarray, slot_idx: int) -> np.ndarray:
        """Crop the inner artwork of a card slot, excluding the elixir droplet & outer border."""
        h, w = frame_bgr.shape[:2]
        x1, y1, x2, y2 = norm_box_to_pixels(self.calib.hand_slots_norm[slot_idx], w, h)
        bw, bh = max(1, x2 - x1), max(1, y2 - y1)
        ix1 = x1 + int(0.18 * bw)
        ix2 = x2 - int(0.14 * bw)
        iy1 = y1 + int(0.22 * bh)
        iy2 = y2 - int(0.14 * bh)
        return frame_bgr[max(0, iy1) : max(0, iy2), max(0, ix1) : max(0, ix2)]

    def extract_elixir(self, frame_bgr: np.ndarray) -> float:
        """Read current elixir (0.0..10.0) from the bottom magenta elixir bar."""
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

    def read_card_readiness(self, frame_bgr: np.ndarray, now_ts: float | None = None) -> list[bool]:
        """
        Detect whether each card slot is colored/playable vs grayscale timeout/cooldown.

        Checks both HSV saturation/vividness of the inner card artwork and local post-click cooldown.
        """
        import time

        ts = time.perf_counter() if now_ts is None else now_ts
        ready: list[bool] = []
        for idx in range(4):
            if ts < self.slot_cooldown_until[idx]:
                ready.append(False)
                continue
            patch = self._crop_slot_artwork(frame_bgr, idx)
            if patch.size == 0:
                ready.append(False)
                continue
            hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
            sat = hsv[:, :, 1]
            val = hsv[:, :, 2]
            mean_sat = float(sat.mean())
            mean_val = float(val.mean())
            vivid_frac = float((sat > 75).mean())
            # Grayscale timeout cards have very low saturation & vivid pixel fraction
            is_ready = mean_sat >= 58.0 and mean_val >= 80.0 and vivid_frac >= 0.18
            ready.append(is_ready)
        return ready

    def extract_hand_cards(self, frame_bgr: np.ndarray) -> list[str]:
        """Match each visible card slot against saved deck templates (with cycle fallback)."""
        candidates = [name for name in self.deck if name in self.templates] or list(self.templates.keys())
        if not candidates:
            return list(self.hand)

        hand: list[str] = []
        for idx in range(4):
            crop = self._crop_slot_artwork(frame_bgr, idx)
            if crop.size == 0:
                hand.append(self.hand[idx])
                continue
            crop_rs = cv2.resize(crop, (48, 56))
            hsv = cv2.cvtColor(crop_rs, cv2.COLOR_BGR2HSV)
            hist = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256])
            cv2.normalize(hist, hist)

            best_name = self.hand[idx]
            best_score = 0.30
            for name in candidates:
                tmpl = self.templates[name]
                tm_score = float(cv2.matchTemplate(crop_rs, tmpl, cv2.TM_CCOEFF_NORMED)[0, 0])
                hist_score = float(cv2.compareHist(hist, self.template_hists[name], cv2.HISTCMP_CORREL))
                combined = 0.65 * tm_score + 0.35 * hist_score
                if combined > best_score:
                    best_score = combined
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

        # Crisp HP bar thresholds tuned for Google Play Games / BlueStacks rendering
        blue_mask = cv2.inRange(hsv, np.array([95, 155, 165]), np.array([118, 255, 255]))
        red_mask1 = cv2.inRange(hsv, np.array([0, 160, 160]), np.array([9, 255, 255]))
        red_mask2 = cv2.inRange(hsv, np.array([170, 160, 160]), np.array([180, 255, 255]))
        red_mask = cv2.bitwise_or(red_mask1, red_mask2)

        units: list[UnitSnapshot] = []
        for team, mask in [(0, blue_mask), (1, red_mask)]:
            num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(mask)
            for lbl in range(1, num_labels):
                area = int(stats[lbl, cv2.CC_STAT_AREA])
                bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
                bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
                if area < 14 or bw < 8 or bh > max(18, ah // 22) or bw < 1.8 * max(bh, 1):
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
            (0, "left"): TowerSnapshot(
                team=0, kind="left", x=3.5, y=25.5, hp=PRINCESS_MAX_HP, max_hp=PRINCESS_MAX_HP
            ),
            (0, "right"): TowerSnapshot(
                team=0, kind="right", x=14.5, y=25.5, hp=PRINCESS_MAX_HP, max_hp=PRINCESS_MAX_HP
            ),
            (0, "king"): TowerSnapshot(team=0, kind="king", x=9.0, y=29.0, hp=KING_MAX_HP, max_hp=KING_MAX_HP),
            (1, "left"): TowerSnapshot(
                team=1, kind="left", x=3.5, y=6.5, hp=PRINCESS_MAX_HP, max_hp=PRINCESS_MAX_HP
            ),
            (1, "right"): TowerSnapshot(
                team=1, kind="right", x=14.5, y=6.5, hp=PRINCESS_MAX_HP, max_hp=PRINCESS_MAX_HP
            ),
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
    ) -> dict[str, Any]:
        """Convert a raw playfield BGR frame into canonical model tensors and HUD state."""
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
        # Strictly enforce grayscale timeout detection: if a slot looks gray/cooling, block it!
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
