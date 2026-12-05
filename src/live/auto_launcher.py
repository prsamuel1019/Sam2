"""Plug-and-play Clash Royale watcher: auto-starts dashboard & opens Chrome when Clash Royale opens."""

from __future__ import annotations

import argparse
import logging
import socket
import sys
import time
import webbrowser
from pathlib import Path
from typing import TYPE_CHECKING

import psutil

from src.config import ROOT_DIR
from src.live.calibration import find_clash_window
from src.live.safe_proc import PopenProcess, popen_fixed
from src.live.win32 import enable_dpi_awareness

if TYPE_CHECKING:
    from collections.abc import Sequence

logger = logging.getLogger(__name__)
CHROME_CANDIDATES: tuple[str, ...] = (
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
)


def is_port_open(host: str = "127.0.0.1", port: int = 8000) -> bool:
    """Return True if a TCP listener is accepting connections on host:port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex((host, port)) == 0


def _terminate_pid_if_dashboard(pid: int, port: int) -> None:
    """Inspect a listening pid and terminate only if it is uvicorn src.dashboard.app."""
    try:
        proc = psutil.Process(pid)
        cmdline = " ".join(proc.cmdline())
        if "uvicorn" not in cmdline or "src.dashboard.app" not in cmdline:
            logger.error("Refusing to terminate non-dashboard process pid=%d (%s)", pid, cmdline)
            raise RuntimeError(f"Port {port} is occupied by a non-dashboard process (pid={pid})")
        proc.terminate()
    except psutil.AccessDenied as exc:
        logger.error("Access denied inspecting/terminating pid=%d on port %d: %s", pid, port, exc)
        raise RuntimeError(f"Access denied terminating pid={pid} on port {port}") from exc
    except (psutil.NoSuchProcess, OSError):
        return


def _terminate_port_listeners(port: int) -> None:
    """Terminate only confirmed dashboard uvicorn processes listening on port."""
    seen_pids: set[int] = set()
    for conn in psutil.net_connections(kind="tcp"):
        if not (conn.laddr and conn.laddr.port == port and conn.pid and conn.pid not in seen_pids):
            continue
        seen_pids.add(conn.pid)
        _terminate_pid_if_dashboard(conn.pid, port)


MAX_TCP_PORT: int = 65535


def ensure_dashboard_running(port: int = 8000, force_restart: bool = False) -> PopenProcess | None:
    """Ensure the local FastAPI dashboard process is listening on port."""
    port_num = int(port)
    if not 1 <= port_num <= MAX_TCP_PORT:
        raise ValueError(f"Port must be 1..{MAX_TCP_PORT}, got {port_num}")
    if is_port_open("127.0.0.1", port_num):
        if not force_restart:
            return None
        _terminate_port_listeners(port_num)
        time.sleep(0.5)
    proc = popen_fixed(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "src.dashboard.app:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port_num),
            "--ws-max-size",
            "4096",
        ],
        cwd=str(ROOT_DIR),
    )
    for _ in range(30):
        if is_port_open("127.0.0.1", port_num):
            break
        time.sleep(0.25)
    return proc


def open_chrome_dashboard(url: str) -> None:
    """Open the dashboard URL in Chrome if installed, otherwise default browser."""
    if not url.startswith(("http://127.0.0.1:", "http://localhost:")):
        raise ValueError("Refusing to open non-local dashboard URL")
    for cp in CHROME_CANDIDATES:
        if Path(cp).exists():
            popen_fixed([cp, url])
            return
    webbrowser.open(url)


def _watch_for_window(url: str) -> None:
    """Poll for a Clash Royale window and launch Chrome once per game session."""
    logger.info("[Launcher] Watching for Clash Royale / Google Play Games / BlueStacks / LDPlayer...")
    opened_for_session = False
    try:
        while True:
            win = find_clash_window()
            if win is not None and not opened_for_session:
                logger.info("[Launcher] Detected '%s' -> opening Chrome dashboard at %s", win["title"], url)
                open_chrome_dashboard(url)
                opened_for_session = True
            elif win is None:
                opened_for_session = False
            time.sleep(2.0)
    except KeyboardInterrupt:
        logger.info("[Launcher] Stopped.")


def build_parser() -> argparse.ArgumentParser:
    """Build argument parser for the Clash Royale AI launcher CLI."""
    parser = argparse.ArgumentParser(description="Plug-and-play Clash Royale AI Launcher")
    parser.add_argument("--watch", action="store_true", help="Wait until Clash Royale window opens, then open Chrome")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--force-restart", action="store_true", help="Restart an existing dashboard process on port")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point to launch and optionally watch for the Clash Royale window."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    enable_dpi_awareness()
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    proc = ensure_dashboard_running(args.port, force_restart=args.force_restart)
    url = f"http://127.0.0.1:{args.port}/?mode=real"
    if not args.watch:
        logger.info("[Launcher] Dashboard ready -> opening Chrome at %s", url)
        open_chrome_dashboard(url)
        if proc is not None:
            proc.wait()
        return 0
    try:
        _watch_for_window(url)
    finally:
        if proc is not None:
            proc.terminate()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
