"""Focused OpenCV vision detectors composed by VisionStateExtractor."""

from __future__ import annotations

import time

import cv2
import numpy as np

from src.env.state_encoder import KING_MAX_HP, PRINCESS_MAX_HP, TowerSnapshot, UnitSnapshot
from src.live.calibration import EmulatorCalibration, norm_box_to_pixels
from src.live.vision_constants import (
    ARTWORK_BOTTOM_MARGIN,
    ARTWORK_LEFT_MARGIN,
    ARTWORK_RIGHT_MARGIN,
    ARTWORK_TOP_MARGIN,
    ELIXIR_COL_THRESHOLD,
    ELIXIR_DEFAULT_FALLBACK,
    ELIXIR_HSV_HIGH,
    ELIXIR_HSV_LOW,
    ELIXIR_MAX,
    HAND_SLOTS,
    READINESS_MIN_MEAN_SAT,
    READINESS_MIN_MEAN_VAL,
    READINESS_MIN_VIVID_FRAC,
    READINESS_VIVID_SAT,
    TOWER_ALIVE_MIN_PIXELS,
    TOWER_ARENA_ACTIVE_PIXELS,
    TOWER_BLUE_HIGH,
    TOWER_BLUE_LOW,
    TOWER_BODY_BOXES,
    TOWER_FULL_FILL,
    TOWER_MIN_FILL,
    TOWER_MIN_PCT,
    TOWER_RED1_HIGH,
    TOWER_RED1_LOW,
    TOWER_RED2_HIGH,
    TOWER_RED2_LOW,
    TOWER_ROI_BOXES,
    UNIT_BLUE_HIGH,
    UNIT_BLUE_LOW,
    UNIT_HEIGHT_DIV,
    UNIT_HP_MAX,
    UNIT_HP_MIN,
    UNIT_HP_REF,
    UNIT_MAX_HEIGHT_MIN,
    UNIT_MIN_AREA,
    UNIT_MIN_ASPECT,
    UNIT_MIN_WIDTH,
    UNIT_RED1_HIGH,
    UNIT_RED1_LOW,
    UNIT_RED2_HIGH,
    UNIT_RED2_LOW,
    UNIT_WIDTH_REF_FRAC,
    UNIT_Y_OFFSET_PX,
)
from src.spec import ARENA_H, ARENA_W


def crop_slot_artwork(frame_bgr: np.ndarray, calib: EmulatorCalibration, slot_idx: int) -> np.ndarray:
    """Crop the inner artwork of a card slot, excluding the elixir droplet & outer border."""
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = norm_box_to_pixels(calib.hand_slots_norm[slot_idx], w, h)
    bw, bh = max(1, x2 - x1), max(1, y2 - y1)
    ix1, ix2 = x1 + int(ARTWORK_LEFT_MARGIN * bw), x2 - int(ARTWORK_RIGHT_MARGIN * bw)
    iy1, iy2 = y1 + int(ARTWORK_TOP_MARGIN * bh), y2 - int(ARTWORK_BOTTOM_MARGIN * bh)
    return frame_bgr[max(0, iy1) : max(0, iy2), max(0, ix1) : max(0, ix2)]


class ElixirReader:
    """Reads player elixir (0..10) from the bottom magenta bar."""

    def read(self, frame_bgr: np.ndarray, calib: EmulatorCalibration) -> float:
        """Estimate current elixir from magenta column fill ratio."""
        h, w = frame_bgr.shape[:2]
        x1, y1, x2, y2 = norm_box_to_pixels(calib.elixir_bar_norm, w, h)
        roi = frame_bgr[y1:y2, x1:x2]
        if roi.size == 0:
            return ELIXIR_DEFAULT_FALLBACK
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, np.array(ELIXIR_HSV_LOW), np.array(ELIXIR_HSV_HIGH))
        col_fill = mask.mean(axis=0) > ELIXIR_COL_THRESHOLD
        if not col_fill.any():
            return 0.0
        filled_ratio = float(np.where(col_fill)[0][-1] + 1) / float(len(col_fill))
        return float(np.clip(filled_ratio * ELIXIR_MAX, 0.0, ELIXIR_MAX))


class CardReadinessDetector:
    """Detects vivid playable cards vs grayscale timeout/cooldown cards."""

    def __init__(self) -> None:
        """Initialize per-slot cooldown timestamps."""
        self.slot_cooldown_until: list[float] = [0.0] * HAND_SLOTS

    def mark_cooldown(self, slot: int, now_ts: float | None, cooldown_s: float) -> None:
        """Block slot for cooldown_s seconds after a click."""
        ts = time.perf_counter() if now_ts is None else now_ts
        if 0 <= slot < HAND_SLOTS:
            self.slot_cooldown_until[slot] = ts + cooldown_s

    def detect(
        self,
        frame_bgr: np.ndarray,
        calib: EmulatorCalibration,
        now_ts: float | None = None,
    ) -> list[bool]:
        """Return readiness booleans for all 4 hand slots."""
        ts = time.perf_counter() if now_ts is None else now_ts
        ready: list[bool] = []
        for idx in range(HAND_SLOTS):
            if ts < self.slot_cooldown_until[idx]:
                ready.append(False)
                continue
            patch = crop_slot_artwork(frame_bgr, calib, idx)
            ready.append(self._is_patch_vivid(patch))
        return ready

    @staticmethod
    def _is_patch_vivid(patch: np.ndarray) -> bool:
        """Return True if artwork patch has color saturation above grayscale threshold."""
        if patch.size == 0:
            return False
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        sat, val = hsv[:, :, 1], hsv[:, :, 2]
        vivid_frac = float((sat > READINESS_VIVID_SAT).mean())
        return (
            float(sat.mean()) >= READINESS_MIN_MEAN_SAT
            and float(val.mean()) >= READINESS_MIN_MEAN_VAL
            and vivid_frac >= READINESS_MIN_VIVID_FRAC
        )


class UnitDetector:
    """Detects friendly/enemy troop HP bars and princess tower HP ratios."""

    def extract_units(self, frame_bgr: np.ndarray, calib: EmulatorCalibration) -> list[UnitSnapshot]:
        """Detect friendly (blue HP bar) and enemy (red HP bar) units inside the arena."""
        h, w = frame_bgr.shape[:2]
        ax1, ay1, ax2, ay2 = norm_box_to_pixels(calib.arena_norm, w, h)
        arena = frame_bgr[ay1:ay2, ax1:ax2]
        if arena.size == 0:
            return []
        ah, aw = arena.shape[:2]
        hsv = cv2.cvtColor(arena, cv2.COLOR_BGR2HSV)
        blue_mask = cv2.inRange(hsv, np.array(UNIT_BLUE_LOW), np.array(UNIT_BLUE_HIGH))
        red_mask = cv2.bitwise_or(
            cv2.inRange(hsv, np.array(UNIT_RED1_LOW), np.array(UNIT_RED1_HIGH)),
            cv2.inRange(hsv, np.array(UNIT_RED2_LOW), np.array(UNIT_RED2_HIGH)),
        )
        self._mask_tower_zones(blue_mask, red_mask, aw, ah)
        return self._scan_components(0, blue_mask, aw, ah) + self._scan_components(1, red_mask, aw, ah)

    @staticmethod
    def _mask_tower_zones(blue_mask: np.ndarray, red_mask: np.ndarray, aw: int, ah: int) -> None:
        """Exclude static tower HP-bar and King badge zones from moving-unit detection."""
        zones = [
            (2.0, 6.2, 0.0, 7.8),
            (12.0, 16.5, 0.0, 7.8),
            (2.0, 6.2, 22.2, 26.5),
            (12.0, 16.5, 22.2, 26.5),
            (6.5, 11.5, 0.0, 6.8),
            (6.5, 11.5, 25.2, 32.0),
        ]
        for gx1, gx2, gy1, gy2 in zones:
            px1, px2 = max(0, int((gx1 / ARENA_W) * aw)), min(aw, int((gx2 / ARENA_W) * aw))
            py1, py2 = max(0, int((gy1 / ARENA_H) * ah)), min(ah, int((gy2 / ARENA_H) * ah))
            blue_mask[py1:py2, px1:px2] = 0
            red_mask[py1:py2, px1:px2] = 0

    @staticmethod
    def _scan_components(team: int, mask: np.ndarray, aw: int, ah: int) -> list[UnitSnapshot]:
        """Convert valid horizontal HP bar connected components into UnitSnapshots."""
        units: list[UnitSnapshot] = []
        num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(mask)
        max_h = max(UNIT_MAX_HEIGHT_MIN, ah // UNIT_HEIGHT_DIV)
        for lbl in range(1, num_labels):
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            bw, bh = int(stats[lbl, cv2.CC_STAT_WIDTH]), int(stats[lbl, cv2.CC_STAT_HEIGHT])
            if area < UNIT_MIN_AREA or bw < UNIT_MIN_WIDTH or bh > max_h or bw < UNIT_MIN_ASPECT * max(bh, 1):
                continue
            cx, cy = centroids[lbl]
            tx = float(np.clip((cx / aw) * ARENA_W, 0.0, ARENA_W - 1.0))
            ty = float(np.clip(((cy + UNIT_Y_OFFSET_PX) / ah) * ARENA_H, 0.0, ARENA_H - 1.0))
            est_hp = float(np.clip((bw / max(aw * UNIT_WIDTH_REF_FRAC, 1.0)) * UNIT_HP_REF, UNIT_HP_MIN, UNIT_HP_MAX))
            units.append(UnitSnapshot(team=team, x=tx, y=ty, hp=est_hp, max_hp=est_hp))
        return units

    def extract_towers(self, frame_bgr: np.ndarray, calib: EmulatorCalibration) -> list[TowerSnapshot]:
        """Read Princess Tower HP bar fill ratios from the live arena frame."""
        h, w = frame_bgr.shape[:2]
        ax1, ay1, ax2, ay2 = norm_box_to_pixels(calib.arena_norm, w, h)
        arena = frame_bgr[ay1:ay2, ax1:ax2]
        towers = {
            (0, "left"): TowerSnapshot(0, "left", 3.5, 25.5, PRINCESS_MAX_HP, PRINCESS_MAX_HP),
            (0, "right"): TowerSnapshot(0, "right", 14.5, 25.5, PRINCESS_MAX_HP, PRINCESS_MAX_HP),
            (0, "king"): TowerSnapshot(0, "king", 9.0, 29.0, KING_MAX_HP, KING_MAX_HP),
            (1, "left"): TowerSnapshot(1, "left", 3.5, 6.5, PRINCESS_MAX_HP, PRINCESS_MAX_HP),
            (1, "right"): TowerSnapshot(1, "right", 14.5, 6.5, PRINCESS_MAX_HP, PRINCESS_MAX_HP),
            (1, "king"): TowerSnapshot(1, "king", 9.0, 2.5, KING_MAX_HP, KING_MAX_HP),
        }
        if arena.size == 0:
            return list(towers.values())
        self._update_princess_hps(arena, towers)
        return list(towers.values())

    @staticmethod
    def _team_bar_mask(roi: np.ndarray, team: int) -> np.ndarray:
        """Build HSV team mask for princess tower bars and sprites."""
        if team == 1:
            return cv2.bitwise_or(
                cv2.inRange(roi, np.array(TOWER_RED1_LOW), np.array(TOWER_RED1_HIGH)),
                cv2.inRange(roi, np.array(TOWER_RED2_LOW), np.array(TOWER_RED2_HIGH)),
            )
        return cv2.inRange(roi, np.array(TOWER_BLUE_LOW), np.array(TOWER_BLUE_HIGH))

    @classmethod
    def _tower_body_counts(cls, hsv: np.ndarray, aw: int, ah: int) -> dict[tuple[int, str], int]:
        """Count team-colored sprite pixels inside each princess tower body region."""
        counts: dict[tuple[int, str], int] = {}
        for key, (gx1, gx2, gy1, gy2) in TOWER_BODY_BOXES.items():
            px1, px2 = int((gx1 / ARENA_W) * aw), int((gx2 / ARENA_W) * aw)
            py1, py2 = int((gy1 / ARENA_H) * ah), int((gy2 / ARENA_H) * ah)
            roi = hsv[max(0, py1) : min(ah, py2), max(0, px1) : min(aw, px2)]
            counts[key] = int((cls._team_bar_mask(roi, key[0]) > 0).sum()) if roi.size else 0
        return counts

    @classmethod
    def _update_princess_hps(cls, arena: np.ndarray, towers: dict[tuple[int, str], TowerSnapshot]) -> None:
        """Update princess tower HPs from HSV HP-bar fill ratios and rubble detection."""
        ah, aw = arena.shape[:2]
        hsv = cv2.cvtColor(arena, cv2.COLOR_BGR2HSV)
        body_counts = cls._tower_body_counts(hsv, aw, ah)
        active_battle = sum(body_counts.values()) >= TOWER_ARENA_ACTIVE_PIXELS
        for (team, kind), (gx1, gx2, gy1, gy2) in TOWER_ROI_BOXES.items():
            px1, px2 = int((gx1 / ARENA_W) * aw), int((gx2 / ARENA_W) * aw)
            py1, py2 = int((gy1 / ARENA_H) * ah), int((gy2 / ARENA_H) * ah)
            roi = hsv[max(0, py1) : min(ah, py2), max(0, px1) : min(aw, px2)]
            if roi.size == 0:
                continue
            mask = cls._team_bar_mask(roi, team)
            fill = float((mask.max(axis=0) > 0).mean())
            if fill > TOWER_MIN_FILL:
                pct = max(TOWER_MIN_PCT, min(1.0, fill / TOWER_FULL_FILL))
                towers[(team, kind)].hp = round(PRINCESS_MAX_HP * pct, 1)
            elif active_battle and body_counts.get((team, kind), 0) < TOWER_ALIVE_MIN_PIXELS:
                towers[(team, kind)].hp = 0.0
