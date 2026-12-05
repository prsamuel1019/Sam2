// @ts-check
/**
 * Dashboard bootstrap entry point: binds UI events, accessibility shortcuts, and WebSocket stream.
 */

import { bindGlobalShortcuts, bindTabKeyboardNav } from "./a11y.js";
import { loadDeckPicker, loadStatus, resetStarterDeck, saveDeck, teachSlotCard } from "./api.js";
import { appState } from "./state.js";
import {
  closeAutoPlayDialog,
  connectWS,
  switchMode,
  toggleAutoPlay,
  toggleHeatmap,
  togglePause,
} from "./ws.js";

/**
 * Bind DOM click and change listeners for controls, tabs, deck editor, and dialog.
 */
function bindEvents() {
  document.getElementById("tabReal")?.addEventListener("click", () => switchMode("real"));
  document.getElementById("tabSim")?.addEventListener("click", () => switchMode("sim"));
  document.getElementById("autoPlayBtn")?.addEventListener("click", toggleAutoPlay);
  document.getElementById("autoplayConfirmBtn")?.addEventListener("click", () => closeAutoPlayDialog(true));
  document.getElementById("autoplayCancelBtn")?.addEventListener("click", () => closeAutoPlayDialog(false));
  document.getElementById("oppSelect")?.addEventListener("change", connectWS);
  document.getElementById("speedSelect")?.addEventListener("change", connectWS);
  document.getElementById("heatmapBtn")?.addEventListener("click", toggleHeatmap);
  document.getElementById("pauseBtn")?.addEventListener("click", togglePause);
  document.getElementById("reconnectBtn")?.addEventListener("click", connectWS);
  document.getElementById("wsRetryBtn")?.addEventListener("click", connectWS);
  document.getElementById("resetDeckBtn")?.addEventListener("click", () => {
    void resetStarterDeck(() => {
      if (appState.currentMode === "sim") connectWS();
    });
  });
  document.getElementById("saveDeckBtn")?.addEventListener("click", () => {
    void saveDeck(() => {
      if (appState.currentMode === "sim") connectWS();
    });
  });
  document.getElementById("teachBtn")?.addEventListener("click", () => {
    void teachSlotCard();
  });
}

/**
 * Initialize dashboard controls, accessibility helpers, REST telemetry, and WS stream.
 */
function initDashboard() {
  bindEvents();
  bindTabKeyboardNav(switchMode);
  bindGlobalShortcuts({
    toggleHeatmap,
    togglePause,
    closeDialog: closeAutoPlayDialog,
  });
  void loadStatus();
  void loadDeckPicker();
  connectWS();
}

initDashboard();
