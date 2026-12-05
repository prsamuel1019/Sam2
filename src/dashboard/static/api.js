// @ts-check
/**
 * REST API calls for status, deck management, and card template calibration.
 */

import { announceStatus } from "./a11y.js";
import { renderDeckSelects } from "./hud.js";
import { appState, escapeHtml, getCsrfToken } from "./state.js";

/**
 * Fetch JSON with error handling and screen-reader status feedback.
 * @param {string} url
 * @param {RequestInit} [options]
 * @returns {Promise<any>}
 */
async function fetchJson(url, options) {
  const resp = await fetch(url, options);
  if (!resp.ok) {
    throw new Error(`HTTP ${resp.status} for ${url}`);
  }
  return resp.json();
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
 * Render baseline comparison metrics into #baselineTableBox.
 * @param {Record<string, any>} evalData
 */
function renderBaselineTable(evalData) {
  const tableBox = document.getElementById("baselineTableBox");
  if (!tableBox || !evalData) return;
  let html = "<table><caption>Win Rate and Crown Metrics Across Baselines</caption>";
  html += '<thead><tr><th scope="col">Agent</th><th scope="col">Win Rate</th>';
  html += '<th scope="col">Mean Crowns</th><th scope="col">Mean Reward</th></tr></thead><tbody>';
  Object.entries(evalData).forEach(([name, stats]) => {
    const wr = ((Number(stats.win_rate) || 0) * 100).toFixed(1);
    const cr = (Number(stats.mean_crowns) || 0).toFixed(2);
    const rw = (Number(stats.mean_reward) || 0).toFixed(2);
    html += `<tr><td>${escapeHtml(name)}</td><td>${wr}%</td><td>${cr}</td><td>${rw}</td></tr>`;
  });
  html += "</tbody></table>";
  tableBox.innerHTML = html;
}

/**
 * Load checkpoint metadata, charts, and baseline evaluation table.
 * @returns {Promise<void>}
 */
export async function loadStatus() {
  try {
    const s = await fetchJson("/api/status");
    const ckptEl = document.getElementById("ckptName");
    const paramEl = document.getElementById("paramCount");
    const devEl = document.getElementById("deviceName");
    if (ckptEl) ckptEl.textContent = s.checkpoint;
    if (paramEl) paramEl.textContent = s.param_count ? Number(s.param_count).toLocaleString() : "-";
    if (devEl) devEl.textContent = String(s.device || "cpu").toUpperCase();

    const box = document.getElementById("chartsBox");
    if (box) {
      box.innerHTML = "";
      if (s.charts && s.charts.training_curves) {
        appendChartFigure(box, "/api/charts/training_curves", "PPO Win Rate & Loss Curves", "Training curves chart");
      }
      if (s.charts && s.charts.baseline_comparison) {
        appendChartFigure(box, "/api/charts/baseline_comparison", "Baseline Win Rate Comparison", "Baseline comparison chart");
      }
    }
    if (s.baseline_eval) renderBaselineTable(s.baseline_eval);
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
    const data = await fetchJson("/api/cards");
    appState.allCards = data.cards || [];
    appState.defaultDeck = data.default_deck || [];
    renderDeckSelects(data.active_deck || appState.defaultDeck);
    const teachSel = /** @type {HTMLSelectElement | null} */ (document.getElementById("teachCard"));
    if (teachSel) {
      teachSel.innerHTML = appState.allCards
        .map((c) => `<option value="${escapeHtml(c.name)}">${escapeHtml(c.name)} (${c.elixir})</option>`)
        .join("");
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
    const res = await fetchJson("/api/deck", {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-CSRF-Token": getCsrfToken() },
      body: JSON.stringify({ deck }),
    });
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
    const res = await fetchJson("/api/capture_template", {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-CSRF-Token": getCsrfToken() },
      body: JSON.stringify({ slot: Number(slotEl.value), card_name: cardEl.value }),
    });
    const msg = res.status === "ok" ? `Saved ${res.card_name}` : res.error || "Capture failed";
    if (statusEl) statusEl.textContent = msg;
    announceStatus(msg);
  } catch (err) {
    const msg = `Capture error: ${err instanceof Error ? err.message : String(err)}`;
    if (statusEl) statusEl.textContent = msg;
    announceStatus(msg);
  }
}
