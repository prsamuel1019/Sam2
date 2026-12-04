@echo off
cd /d "%~dp0"
echo Starting ClashRoyale-RL Plug-and-Play Watcher...
echo As soon as you open Clash Royale, Chrome will open automatically with Live View + Heatmap + Enable Auto-Play.
".venv\Scripts\python.exe" -m src.live.auto_launcher --watch
pause
