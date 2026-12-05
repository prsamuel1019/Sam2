"""Hand-slot card template and histogram matcher (invariant to grayscale cooldowns)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import cv2
import numpy as np

from src.live.vision_constants import (
    HAND_SLOTS,
    HIST_BINS,
    HIST_RANGES,
    MATCH_HIST_WEIGHT,
    MATCH_MIN_SCORE,
    MATCH_TEMPLATE_WEIGHT,
    TEMPLATE_SIZE,
)
from src.live.vision_detectors import crop_slot_artwork

if TYPE_CHECKING:
    from pathlib import Path

    from src.live.calibration import EmulatorCalibration


class TemplateMatcher:
    """Matches visible hand slot artwork against saved card PNG templates."""

    def __init__(self, template_dir: Path | None) -> None:
        """Load initial card templates from template_dir."""
        self.template_dir = template_dir
        self.templates: dict[str, np.ndarray] = {}
        self.template_grays: dict[str, np.ndarray] = {}
        self.template_hists: dict[str, np.ndarray] = {}
        self.reload()

    def reload(self) -> None:
        """Load all saved card PNG templates and compute grayscale + HSV representations."""
        self.templates.clear()
        self.template_grays.clear()
        self.template_hists.clear()
        if self.template_dir is None or not self.template_dir.exists():
            return
        for p in self.template_dir.glob("*.png"):
            img = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if img is not None:
                rs = cv2.resize(img, TEMPLATE_SIZE)
                self.templates[p.stem] = rs
                self.template_grays[p.stem] = cv2.cvtColor(rs, cv2.COLOR_BGR2GRAY)
                self.template_hists[p.stem] = self._calc_hist(rs)

    @staticmethod
    def _calc_hist(img_bgr: np.ndarray) -> np.ndarray:
        """Compute normalized 2D Hue-Saturation histogram."""
        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, list(HIST_BINS), list(HIST_RANGES))
        cv2.normalize(hist, hist)
        return np.asarray(hist)

    def match_hand(
        self,
        frame_bgr: np.ndarray,
        calib: EmulatorCalibration,
        deck: list[str],
        fallback_hand: list[str],
    ) -> list[str]:
        """Identify each hand slot card via template + histogram correlation."""
        candidates = [name for name in deck if name in self.templates] or list(self.templates.keys())
        if not candidates:
            return list(fallback_hand)
        hand: list[str] = []
        for idx in range(HAND_SLOTS):
            crop = crop_slot_artwork(frame_bgr, calib, idx)
            hand.append(self._match_slot(crop, candidates, fallback_hand[idx]))
        return hand

    def _match_slot(self, crop: np.ndarray, candidates: list[str], fallback: str) -> str:
        """Match a single slot crop against candidate templates (invariant to grayscale cooldown)."""
        if crop.size == 0:
            return fallback
        crop_rs = cv2.resize(crop, TEMPLATE_SIZE)
        crop_gray = cv2.cvtColor(crop_rs, cv2.COLOR_BGR2GRAY)
        hist = self._calc_hist(crop_rs)
        best_name, best_score = fallback, MATCH_MIN_SCORE
        for name in candidates:
            gray_tm = float(cv2.matchTemplate(crop_gray, self.template_grays[name], cv2.TM_CCOEFF_NORMED)[0, 0])
            hist_score = max(0.0, float(cv2.compareHist(hist, self.template_hists[name], cv2.HISTCMP_CORREL)))
            score = max(gray_tm, MATCH_TEMPLATE_WEIGHT * gray_tm + MATCH_HIST_WEIGHT * hist_score)
            if score > best_score:
                best_score, best_name = score, name
        return best_name
