// @ts-check
/**
 * REST API calls for status, deck management, and card template calibration.
 */

import { announceStatus } from "./a11y.js";
import { renderDeckSelects } from "./hud.js";
import { appState, getCsrfToken } from "./state.js";

/**
 * Fetch JSON with error handling and screen-reader status feedback.
 * @template T
 * @param {string} url
 * @param {RequestInit} [options]
 * @returns {Promise<T>}
 */
async function fetchJson(url, options) {
  const resp = await fetch(url, options);
  if (!resp.ok) {
    throw new Error(`HTTP ${resp.status} for ${url}`);
  }
  return /** @type {Promise<T>} */ (resp.json());
}

/**
 * Append a Proof-of-Learning chart figure to #chartsBox.
 * @param {HTMLElement} box
 * @param {string} src
 * @param {string} captionText
 * @param {string} altText
 */
function appendChartFigure(box, src, captionText, altText) {
  const fig = document.createElement("figure");
  const img = document.createElement("img");
  img.src = src;
  img.alt = altText;
  img.loading = "lazy";
  const cap = document.createElement("figcaption");
  cap.textContent = captionText;
  fig.appendChild(img);
  fig.appendChild(cap);
  box.appendChild(fig);
}

/**
 * Build a table cell (<th> or <td>) with optional scope attribute.
 * @param {"th" | "td"} tag
 * @param {string} text
 * @param {string} [scope]
 * @returns {HTMLTableCellElement}
 */
function makeCell(tag, text, scope) {
  const cell = document.createElement(tag);
  cell.textContent = text;
  if (scope) cell.scope = scope;
  return cell;
}

/**
 * Render baseline comparison metrics into #baselineTableBox using safe DOM nodes.
 * @param {Record<string, import("./types.js").BaselineEntry> | import("./types.js").BaselineEntry[]} evalData
 */
function renderBaselineTable(evalData) {
  const tableBox = document.getElementById("baselineTableBox");
  if (!tableBox || !evalData) return;
  const table = document.createElement("table");
  const cap = document.createElement("caption");
  cap.textContent = "Win Rate and Crown Metrics Across Baselines";
  const thead = document.createElement("thead");
  const headRow = document.createElement("tr");
  ["Agent", "Win Rate", "Mean Crowns", "Mean Reward"].forEach((col) => {
    headRow.appendChild(makeCell("th", col, "col"));
  });
  thead.appendChild(headRow);
  const tbody = document.createElement("tbody");
  /** @type {Array<[string, import("./types.js").BaselineEntry]>} */
  const rows = Array.isArray(evalData)
    ? evalData.map((s) => [String(s.name || ""), s])
    : Object.entries(evalData);
  rows.forEach(([name, stats]) => {
    const tr = document.createElement("tr");
    const wr = ((Number(stats.win_rate) || 0) * 100).toFixed(1);
    const cr = (Number(stats.avg_player_crowns ?? stats.mean_crowns) || 0).toFixed(2);
    const rw = (Number(stats.mean_reward) || 0).toFixed(2);
    [String(name), `${wr}%`, cr, rw].forEach((val) => tr.appendChild(makeCell("td", val)));
    tbody.appendChild(tr);
  });
  table.append(cap, thead, tbody);
  tableBox.replaceChildren(table);
}

/**
 * Load checkpoint metadata, charts, and baseline evaluation table.
 * @returns {Promise<void>}
 */
export async function loadStatus() {
  try {
    const s = /** @type {import("./types.js").StatusResponse} */ (await fetchJson("/api/status"));
    const ckptEl = document.getElementById("ckptName");
    const paramEl = document.getElementById("paramCount");
    const devEl = document.getElementById("deviceName");
    if (ckptEl) ckptEl.textContent = s.checkpoint;
    if (paramEl) paramEl.textContent = s.param_count ? Number(s.param_count).toLocaleString() : "-";
    if (devEl) devEl.textContent = String(s.device || "cpu").toUpperCase();

    const box = document.getElementById("chartsBox");
    if (box) {
      box.replaceChildren();
      if (s.has_training_curves || s.charts?.training_curves) {
        appendChartFigure(
          box,
          "/api/charts/training_curves",
          "PPO Win Rate & Loss Curves",
          "Training curves chart",
        );
      }
      if (s.has_baseline_chart || s.charts?.baseline_comparison) {
        appendChartFigure(
          box,
          "/api/charts/baseline_comparison",
          "Baseline Win Rate Comparison",
          "Baseline comparison chart",
        );
      }
    }
    const baseData = s.baselines || s.baseline_eval;
    if (baseData && (Array.isArray(baseData) ? baseData.length > 0 : Object.keys(baseData).length > 0)) {
      renderBaselineTable(baseData);
    }
  } catch (err) {
    announceStatus(`Failed to load dashboard status: ${err instanceof Error ? err.message : String(err)}`);
  }
}

/**
 * Load all 110 cards and active 8-card deck into deck and calibration selectors.
 * @returns {Promise<void>}
 */
export async function loadDeckPicker() {
  try {
    const data = /** @type {import("./types.js").CardsResponse} */ (await fetchJson("/api/cards"));
    appState.allCards = data.cards || [];
    appState.defaultDeck = data.default_deck || [];
    renderDeckSelects(data.active_deck || appState.defaultDeck);
    const teachSel = /** @type {HTMLSelectElement | null} */ (document.getElementById("teachCard"));
    if (teachSel) {
      const opts = appState.allCards.map((c) => {
        const opt = document.createElement("option");
        opt.value = c.name;
        opt.textContent = `${c.name} (${c.elixir})`;
        return opt;
      });
      teachSel.replaceChildren(...opts);
    }
  } catch (err) {
    announceStatus(`Failed to load card list: ${err instanceof Error ? err.message : String(err)}`);
  }
}

/**
 * Persist the selected 8-card deck to /api/deck and reconnect if needed.
 * @param {() => void} onDeckUpdated
 * @returns {Promise<void>}
 */
export async function saveDeck(onDeckUpdated) {
  const deck = [];
  for (let i = 0; i < 8; i++) {
    const sel = /** @type {HTMLSelectElement | null} */ (document.getElementById(`deckSlot_${i}`));
    if (sel) deck.push(sel.value);
  }
  try {
    const res = /** @type {import("./types.js").ApiMutationResponse} */ (
      await fetchJson("/api/deck", {
        method: "POST",
        headers: { "Content-Type": "application/json", "X-CSRF-Token": getCsrfToken() },
        body: JSON.stringify({ deck }),
      })
    );
    if (res.status === "ok") {
      announceStatus("Active 8-card deck updated.");
      onDeckUpdated();
    } else {
      announceStatus(res.error || "Invalid deck selection.");
    }
  } catch (err) {
    announceStatus(`Error saving deck: ${err instanceof Error ? err.message : String(err)}`);
  }
}

/**
 * Reset deck selectors back to the starter 8-card deck and save it.
 * @param {() => void} onDeckUpdated
 * @returns {Promise<void>}
 */
export async function resetStarterDeck(onDeckUpdated) {
  if (appState.defaultDeck.length === 8) {
    renderDeckSelects(appState.defaultDeck);
    await saveDeck(onDeckUpdated);
  }
}

/**
 * Capture a card template from the live Clash Royale hand slot.
 * @returns {Promise<void>}
 */
export async function teachSlotCard() {
  const slotEl = /** @type {HTMLSelectElement | null} */ (document.getElementById("teachSlot"));
  const cardEl = /** @type {HTMLSelectElement | null} */ (document.getElementById("teachCard"));
  const statusEl = document.getElementById("teachStatus");
  if (!slotEl || !cardEl) return;
  if (statusEl) statusEl.textContent = "Capturing…";
  try {
    const res = /** @type {import("./types.js").ApiMutationResponse} */ (
      await fetchJson("/api/capture_template", {
        method: "POST",
        headers: { "Content-Type": "application/json", "X-CSRF-Token": getCsrfToken() },
        body: JSON.stringify({ slot: Number(slotEl.value), card_name: cardEl.value }),
      })
    );
    const msg = res.status === "ok" ? `Saved ${res.card_name}` : res.error || "Capture failed";
    if (statusEl) statusEl.textContent = msg;
    announceStatus(msg);
  } catch (err) {
    const msg = `Capture error: ${err instanceof Error ? err.message : String(err)}`;
    if (statusEl) statusEl.textContent = msg;
    announceStatus(msg);
  }
}
