"""Plug-and-play Clash Royale watcher: auto-starts dashboard & opens Chrome when Clash Royale opens."""

from __future__ import annotations

import argparse
import socket
import subprocess
import sys
import time
import webbrowser
from pathlib import Path

import psutil

from src.live.calibration import find_clash_window

ROOT_DIR = Path(__file__).resolve().parents[2]


def is_port_open(host: str = "127.0.0.1", port: int = 8000) -> bool:
    """Return True if a TCP listener is accepting connections on host:port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex((host, port)) == 0


def _terminate_port_listeners(port: int) -> None:
    """Safely terminate local TCP processes listening on the target port without shell calls."""
    seen_pids: set[int] = set()
    for conn in psutil.net_connections(kind="tcp"):
        if conn.laddr and conn.laddr.port == port and conn.pid and conn.pid not in seen_pids:
            seen_pids.add(conn.pid)
            try:
                psutil.Process(conn.pid).terminate()
            except (psutil.Error, OSError):
                continue


def ensure_dashboard_running(port: int = 8000, force_restart: bool = False) -> subprocess.Popen | None:
    """Ensure the local FastAPI dashboard process is listening on port."""
    port_num = int(port)
    if not 1 <= port_num <= 65535:
        raise ValueError(f"Port must be 1..65535, got {port_num}")
    if is_port_open("127.0.0.1", port_num):
        if not force_restart:
            return None
        _terminate_port_listeners(port_num)
        time.sleep(0.5)
    proc = subprocess.Popen(  # nosec B603 - fixed uvicorn module invocation with validated local port
        [sys.executable, "-m", "uvicorn", "src.dashboard.app:app", "--host", "127.0.0.1", "--port", str(port_num)],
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
    chrome_paths = [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    ]
    for cp in chrome_paths:
        if Path(cp).exists():
            subprocess.Popen([cp, url])  # nosec B603 - hardcoded browser path with validated local URL
            return
    webbrowser.open(url)


def main() -> None:
    """CLI entry point to launch and optionally watch for the Clash Royale window."""
    parser = argparse.ArgumentParser(description="Plug-and-play Clash Royale AI Launcher")
    parser.add_argument("--watch", action="store_true", help="Wait until Clash Royale window opens, then open Chrome")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    proc = ensure_dashboard_running(args.port, force_restart=True)
    url = f"http://127.0.0.1:{args.port}/?mode=real"

    if not args.watch:
        print(f"[Launcher] Dashboard ready -> opening Chrome at {url}")
        open_chrome_dashboard(url)
        if proc is not None:
            proc.wait()
        return

    print("[Launcher] Watching for Clash Royale / Google Play Games / BlueStacks / LDPlayer...")
    opened_for_session = False
    try:
        while True:
            win = find_clash_window()
            if win is not None and not opened_for_session:
                print(f"[Launcher] Detected '{win['title']}' -> opening Chrome dashboard at {url}")
                open_chrome_dashboard(url)
                opened_for_session = True
            elif win is None:
                opened_for_session = False
            time.sleep(1.5)
    except KeyboardInterrupt:
        if proc is not None:
            proc.terminate()


if __name__ == "__main__":
    main()
