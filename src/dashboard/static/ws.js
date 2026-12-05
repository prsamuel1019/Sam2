// @ts-check
/**
 * WebSocket lifecycle, mode switching, auto-play dialog, and playback controls.
 */

import { announceStatus, hideConnectionAlert, showConnectionAlert } from "./a11y.js";
import { drawArena } from "./canvas.js";
import { updateDockAndHUD } from "./hud.js";
import { appState, getCsrfToken, reducedMotionQuery } from "./state.js";

/**
 * Connect (or reconnect) to /ws/battle using the active mode, opponent, and speed.
 */
export function connectWS() {
  if (appState.reconnectTimer !== null) {
    window.clearTimeout(appState.reconnectTimer);
    appState.reconnectTimer = null;
  }
  if (appState.ws) {
    appState.intentionalClose = true;
    appState.ws.close();
  }
  const oppSel = /** @type {HTMLSelectElement | null} */ (document.getElementById("oppSelect"));
  const spdSel = /** @type {HTMLSelectElement | null} */ (document.getElementById("speedSelect"));
  const opp = oppSel ? oppSel.value : "curriculum";
  const spd = spdSel ? spdSel.value : "1.0";
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(
    `${proto}://${location.host}/ws/battle?mode=${appState.currentMode}&opponent=${opp}&speed=${spd}&dry_run=true`,
  );
  appState.ws = ws;

  ws.onopen = () => {
    appState.intentionalClose = false;
    hideConnectionAlert();
    const ann = document.getElementById("wsAnnounce");
    if (ann) ann.textContent = "Connected to live tactical stream.";
  };

  ws.onmessage = (ev) => {
    if (appState.paused) return;
    const frame = /** @type {import("./types.js").ArenaFrame} */ (JSON.parse(ev.data));
    if (frame.error) {
      showConnectionAlert(`Server notice: ${frame.error}`);
      return;
    }
    const now = performance.now();
    const minFrameMs = reducedMotionQuery.matches ? 250 : 66;
    if (now - appState.lastDrawTs < minFrameMs) return;
    appState.lastDrawTs = now;
    drawArena(frame, appState.showHeatmap);
    updateDockAndHUD(frame);
  };

  ws.onclose = () => {
    if (appState.intentionalClose) return;
    showConnectionAlert("WebSocket disconnected. Reconnecting automatically…");
    appState.reconnectTimer = window.setTimeout(connectWS, 1500);
  };
}

/**
 * Switch between AI Simulator Arena and Real Clash Royale Mirror tabs.
 * @param {"sim" | "real"} mode
 */
export function switchMode(mode) {
  appState.currentMode = mode;
  const isReal = mode === "real";
  const tabSim = document.getElementById("tabSim");
  const tabReal = document.getElementById("tabReal");
  if (tabSim && tabReal) {
    tabSim.setAttribute("aria-selected", String(!isReal));
    tabSim.tabIndex = isReal ? -1 : 0;
    tabReal.setAttribute("aria-selected", String(isReal));
    tabReal.tabIndex = isReal ? 0 : -1;
  }
  const panelSim = document.getElementById("panelSim");
  const panelReal = document.getElementById("panelReal");
  if (panelSim) panelSim.hidden = isReal;
  if (panelReal) panelReal.hidden = !isReal;

  ["oppSelectWrap", "speedSelectWrap"].forEach((id) => {
    const el = document.getElementById(id);
    if (el) el.classList.toggle("hidden", isReal);
  });
  const autoBtn = document.getElementById("autoPlayBtn");
  if (autoBtn) autoBtn.classList.toggle("hidden", !isReal);
  announceStatus(
    isReal ? "Switched to Real Clash Royale Mirror mode." : "Switched to AI Simulator Arena mode.",
  );
  connectWS();
}

/**
 * Update auto-play state and transmit authenticated command over WebSocket.
 * @param {boolean} enabled
 */
export function setAutoPlayState(enabled) {
  appState.autoPlay = enabled;
  const btn = document.getElementById("autoPlayBtn");
  if (btn) {
    btn.textContent = appState.autoPlay ? "LIVE AUTO-PLAY: ON" : "Enable Auto-Play (Dry-Run)";
    btn.className = appState.autoPlay ? "autoplay-on" : "autoplay-off";
    btn.setAttribute("aria-pressed", String(appState.autoPlay));
  }
  if (appState.ws && appState.ws.readyState === WebSocket.OPEN) {
    appState.ws.send(
      JSON.stringify({ action: "set_autoplay", enabled: appState.autoPlay, csrf_token: getCsrfToken() }),
    );
  }
  announceStatus(
    appState.autoPlay ? "Live auto-play requested." : "Auto-play disabled; dry-run mode active.",
  );
}

/**
 * Open confirmation dialog when enabling auto-play, or immediately disable it.
 */
export function toggleAutoPlay() {
  if (appState.autoPlay) {
    setAutoPlayState(false);
    return;
  }
  const dlg = /** @type {HTMLDialogElement | null} */ (document.getElementById("autoplayDialog"));
  if (dlg && typeof dlg.showModal === "function") {
    dlg.showModal();
  } else if (window.confirm("Enable live Win32/ADB clicks on Clash Royale?")) {
    setAutoPlayState(true);
  }
}

/**
 * Close the auto-play confirmation dialog and optionally enable live control.
 * @param {boolean} confirmed
 */
export function closeAutoPlayDialog(confirmed) {
  const dlg = /** @type {HTMLDialogElement | null} */ (document.getElementById("autoplayDialog"));
  if (dlg && dlg.open) dlg.close();
  if (confirmed) setAutoPlayState(true);
  document.getElementById("autoPlayBtn")?.focus();
}

/**
 * Toggle 18x32 spatial heatmap overlay visibility.
 */
export function toggleHeatmap() {
  appState.showHeatmap = !appState.showHeatmap;
  const btn = document.getElementById("heatmapBtn");
  if (btn) {
    btn.textContent = `Heatmap: ${appState.showHeatmap ? "ON" : "OFF"}`;
    btn.classList.toggle("toggle-on", appState.showHeatmap);
    btn.setAttribute("aria-pressed", String(appState.showHeatmap));
  }
  announceStatus(`Placement heatmap ${appState.showHeatmap ? "enabled" : "hidden"}.`);
}

/**
 * Toggle live stream rendering pause state.
 */
export function togglePause() {
  appState.paused = !appState.paused;
  const btn = document.getElementById("pauseBtn");
  if (btn) {
    btn.textContent = appState.paused ? "Resume" : "Pause";
    btn.setAttribute("aria-pressed", String(appState.paused));
  }
  announceStatus(appState.paused ? "Stream paused." : "Stream resumed.");
}
