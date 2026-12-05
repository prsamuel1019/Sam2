// @ts-check
/**
 * Accessibility helpers: polite live announcements, throttled arena summary,
 * accessible heatmap table, manual tab activation, shortcuts, and modal trap.
 */

import { chosenCard, crowns, isAlly } from "./frame_view.js";
import { appState } from "./state.js";

const SUMMARY_INTERVAL_MS = 2000;

/**
 * Announce a status update to screen readers via #statusMsg.
 * @param {string} message
 */
export function announceStatus(message) {
  const el = document.getElementById("statusMsg");
  if (!el) return;
  el.textContent = "";
  window.setTimeout(() => {
    el.textContent = message;
  }, 20);
}

/**
 * Update the throttled screen-reader summary of the tactical arena (<= 1 per 2s).
 * @param {import("./types.js").ArenaFrame} frame
 */
export function updateArenaSummary(frame) {
  const now = performance.now();
  if (now - appState.lastSummaryTs < SUMMARY_INTERVAL_MS) return;
  appState.lastSummaryTs = now;
  const el = document.getElementById("arenaSummary");
  if (!el) return;
  const units = frame.units || [];
  const ally = units.filter((u) => isAlly(u)).length;
  const enemy = units.filter((u) => !isAlly(u)).length;
  const [allyCrowns, enemyCrowns] = crowns(frame);
  const action = chosenCard(frame);
  el.textContent =
    `Elixir ${Number(frame.elixir || 0).toFixed(1)}, ` +
    `Crowns ${allyCrowns} to ${enemyCrowns}, ` +
    `Units ${ally} ally vs ${enemy} enemy, Action ${action}.`;
}

/**
 * Populate the accessible top-5 heatmap tiles table under the arena canvas.
 * @param {number[][]} heatmap
 */
export function updateHeatmapTable(heatmap) {
  const tbody = document.getElementById("heatmapTableBody");
  if (!tbody || !Array.isArray(heatmap) || heatmap.length === 0) return;
  /** @type {Array<{x: number, y: number, val: number}>} */
  const cells = [];
  for (let y = 0; y < heatmap.length; y++) {
    for (let x = 0; x < heatmap[y].length; x++) {
      const val = Number(heatmap[y][x] || 0);
      if (val > 0) cells.push({ x, y, val });
    }
  }
  cells.sort((a, b) => b.val - a.val);
  const top5 = cells.slice(0, 5);
  if (top5.length === 0) {
    const tr = document.createElement("tr");
    const td = document.createElement("td");
    td.colSpan = 3;
    td.textContent = "No active placement probabilities";
    tr.appendChild(td);
    tbody.replaceChildren(tr);
    return;
  }
  const rows = top5.map((c, idx) => {
    const tr = document.createElement("tr");
    [String(idx + 1), `(${c.x}, ${c.y})`, `${(c.val * 100).toFixed(1)}%`].forEach((txt) => {
      const td = document.createElement("td");
      td.textContent = txt;
      tr.appendChild(td);
    });
    return tr;
  });
  tbody.replaceChildren(...rows);
}

/**
 * Bind WAI-ARIA manual tab activation (ArrowLeft/Right/Home/End move focus; Enter/Space activate).
 * @param {(mode: "sim" | "real") => void} onActivateMode
 */
export function bindTabKeyboardNav(onActivateMode) {
  const tabs = /** @type {HTMLButtonElement[]} */ (Array.from(document.querySelectorAll('[role="tab"]')));
  tabs.forEach((tab, idx) => {
    tab.addEventListener("keydown", (ev) => {
      if (ev.key === "ArrowRight" || ev.key === "ArrowLeft") {
        ev.preventDefault();
        const nextIdx =
          ev.key === "ArrowRight" ? (idx + 1) % tabs.length : (idx - 1 + tabs.length) % tabs.length;
        tabs[nextIdx].focus();
      } else if (ev.key === "Home") {
        ev.preventDefault();
        tabs[0].focus();
      } else if (ev.key === "End") {
        ev.preventDefault();
        tabs[tabs.length - 1].focus();
      } else if (ev.key === "Enter" || ev.key === " ") {
        ev.preventDefault();
        const mode = tab.id === "tabReal" ? "real" : "sim";
        onActivateMode(mode);
        const panel = document.getElementById(mode === "real" ? "panelReal" : "panelSim");
        panel?.focus();
      }
    });
  });
}

/**
 * Bind Alt+H / Alt+P shortcuts and modal focus trap for #autoplayDialog.
 * @param {{toggleHeatmap: () => void, togglePause: () => void, closeDialog: (confirmed: boolean) => void}} handlers
 */
export function bindGlobalShortcuts(handlers) {
  document.addEventListener("keydown", (ev) => {
    if (ev.altKey && !ev.ctrlKey && !ev.metaKey) {
      const k = ev.key.toLowerCase();
      if (k === "h") {
        ev.preventDefault();
        handlers.toggleHeatmap();
      } else if (k === "p") {
        ev.preventDefault();
        handlers.togglePause();
      }
    }
    const dlg = /** @type {HTMLDialogElement | null} */ (document.getElementById("autoplayDialog"));
    if (dlg && dlg.open && ev.key === "Escape") {
      ev.preventDefault();
      handlers.closeDialog(false);
    }
  });
}

/**
 * Render an error alert banner safely without duplicating identical alerts.
 * @param {string} message
 */
export function showConnectionAlert(message) {
  const alertEl = document.getElementById("wsAlert");
  const textEl = document.getElementById("wsAlertText");
  if (!alertEl || !textEl) return;
  if (appState.lastAlertMsg !== message) {
    textEl.textContent = message;
    appState.lastAlertMsg = message;
  }
  alertEl.classList.remove("hidden");
}

/**
 * Hide the WebSocket alert banner and reset deduplication state.
 */
export function hideConnectionAlert() {
  const alertEl = document.getElementById("wsAlert");
  if (alertEl) alertEl.classList.add("hidden");
  appState.lastAlertMsg = "";
}
