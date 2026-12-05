// @ts-check
/**
 * Shared dashboard state and safe DOM/CSRF utilities.
 */

/** @typedef {{
 *   currentMode: "sim" | "real",
 *   ws: WebSocket | null,
 *   showHeatmap: boolean,
 *   paused: boolean,
 *   autoPlay: boolean,
 *   wins: number,
 *   losses: number,
 *   lastWinnerSent: string | null,
 *   allCards: Array<{name: string, elixir: number}>,
 *   defaultDeck: string[],
 *   intentionalClose: boolean,
 *   lastDrawTs: number,
 *   lastAlertMsg: string,
 *   lastSummaryTs: number,
 *   reconnectTimer: number | null,
 * }} DashboardState */

/** @type {DashboardState} */
export const appState = {
  currentMode: "sim",
  ws: null,
  showHeatmap: true,
  paused: false,
  autoPlay: false,
  wins: 0,
  losses: 0,
  lastWinnerSent: null,
  allCards: [],
  defaultDeck: [],
  intentionalClose: false,
  lastDrawTs: 0,
  lastAlertMsg: "",
  lastSummaryTs: 0,
  reconnectTimer: null,
};

/** @type {MediaQueryList} */
export const reducedMotionQuery = window.matchMedia("(prefers-reduced-motion: reduce)");

/**
 * Read the per-session CSRF token injected into index.html.
 * @returns {string}
 */
export function getCsrfToken() {
  const meta = document.querySelector('meta[name="csrf-token"]');
  return meta ? meta.getAttribute("content") || "" : "";
}

/**
 * Escape HTML special characters for safe innerHTML interpolation.
 * @param {string} value
 * @returns {string}
 */
export function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}
