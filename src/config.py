"""Centralized configuration, filesystem paths, and runtime environment flags."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT_DIR: Path = Path(__file__).resolve().parents[1]
DATA_DIR: Path = ROOT_DIR / "data"
STATIC_DIR: Path = ROOT_DIR / "src" / "dashboard" / "static"
LOGS_DIR: Path = ROOT_DIR / "logs"
CKPT_DIR: Path = ROOT_DIR / "checkpoints"
TEMPLATE_DIR: Path = DATA_DIR / "card_templates"
DEFAULT_CALIB_PATH: Path = DATA_DIR / "calibration.json"
CARD_MECHANICS_PATH: Path = DATA_DIR / "card_mechanics.json"
ENRICHED_CARDS_PATH: Path = DATA_DIR / "cards_enriched.json"
RAW_CARDS_CSV_PATH: Path = DATA_DIR / "clash_royale_cards_raw.csv"
RUNTIME_DIR: Path = ROOT_DIR / "runtime"


@dataclass(frozen=True)
class Settings:
    """Immutable runtime settings resolved from environment variables."""

    root_dir: Path = ROOT_DIR
    data_dir: Path = DATA_DIR
    static_dir: Path = STATIC_DIR
    logs_dir: Path = LOGS_DIR
    ckpt_dir: Path = CKPT_DIR
    template_dir: Path = TEMPLATE_DIR
    calibration_path: Path = DEFAULT_CALIB_PATH
    allow_live_control: bool = False
    dashboard_debug: bool = False
    allowed_hosts: tuple[str, ...] = ("127.0.0.1", "localhost", "[::1]")

    @classmethod
    def from_env(cls) -> Settings:
        """Build Settings from current process environment variables."""
        raw_hosts = os.environ.get("DASHBOARD_ALLOWED_HOSTS", "")
        hosts = tuple(h.strip() for h in raw_hosts.split(",") if h.strip()) or (
            "127.0.0.1",
            "localhost",
            "[::1]",
        )
        return cls(
            allow_live_control=os.environ.get("ALLOW_LIVE_CONTROL", "0") == "1",
            dashboard_debug=os.environ.get("DASHBOARD_DEBUG", "0") == "1",
            allowed_hosts=hosts,
        )
