// @ts-check
/**
 * HUD, hand dock, deck selector grid, confidence meters, and tactical decision log.
 */

import { updateArenaSummary, updateHeatmapTable } from "./a11y.js";
import { appState, escapeHtml } from "./state.js";

/**
 * Populate the 8 deck slot <select> controls in #deckGrid.
 * @param {string[]} activeDeck
 */
export function renderDeckSelects(activeDeck) {
  const grid = document.getElementById("deckGrid");
  if (!grid) return;
  grid.innerHTML = "";
  for (let i = 0; i < 8; i++) {
    const sel = document.createElement("select");
    sel.id = `deckSlot_${i}`;
    sel.setAttribute("aria-label", `Deck Slot ${i + 1}`);
    appState.allCards.forEach((c) => {
      const opt = document.createElement("option");
      opt.value = c.name;
      opt.textContent = `${c.name} (${c.elixir})`;
      if (activeDeck[i] === c.name) opt.selected = true;
      sel.appendChild(opt);
    });
    grid.appendChild(sel);
  }
}

/**
 * Render the 4-card hand + next card preview and elixir progressbar.
 * @param {Record<string, any>} frame
 */
function updateHandDock(frame) {
  const handRow = document.getElementById("handRow");
  if (handRow) {
    let html = `<div class="next-card"><span>NEXT</span><strong>${escapeHtml(frame.next_card || "-")}</strong></div>`;
    (frame.hand || []).forEach((/** @type {any} */ card, /** @type {number} */ idx) => {
      const active = frame.chosen_slot === idx ? "active-play" : "";
      const unaff = card.affordable ? "" : "unaffordable";
      html += `<div class="card-slot ${active} ${unaff}">`;
      html += `<div class="card-cost">${card.cost}</div>`;
      html += `<div class="card-name">${escapeHtml(card.name)}</div></div>`;
    });
    handRow.innerHTML = html;
  }

  const elix = Number(frame.elixir || 0);
  const elixNum = document.getElementById("elixirNum");
  const elixBar = document.getElementById("elixirBar");
  const elixTrack = document.getElementById("elixirTrack");
  if (elixNum) elixNum.textContent = String(Math.floor(elix));
  if (elixBar) elixBar.style.width = `${Math.min(100, (elix / 10) * 100)}%`;
  if (elixTrack) {
    elixTrack.setAttribute("aria-valuenow", elix.toFixed(1));
    elixTrack.setAttribute("aria-valuetext", `${elix.toFixed(1)} of 10 elixir`);
  }
}

/**
 * Render card selection confidence meters with role="meter".
 * @param {Record<string, any>} frame
 */
function updateCardBars(frame) {
  const barsEl = document.getElementById("cardBars");
  if (!barsEl) return;
  const labels = (frame.hand || []).map((/** @type {any} */ c) => c.name).concat(["WAIT"]);
  barsEl.innerHTML = (frame.card_probs || [])
    .map((/** @type {number} */ p, /** @type {number} */ idx) => {
      const pct = Math.round(p * 100);
      const label = escapeHtml(labels[idx] || `Slot ${idx + 1}`);
      return (
        `<div class="bar-row">` +
        `<div class="bar-label">${label}</div>` +
        `<div class="bar-track" role="meter" aria-label="${label} confidence" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${pct}">` +
        `<div class="bar-fill" style="width:${pct}%"></div></div>` +
        `<div class="bar-pct">${pct}%</div></div>`
      );
    })
    .join("");
}

/**
 * Append a new non-WAIT play event to #actionLog.
 * @param {Record<string, any>} frame
 */
function updateActionLog(frame) {
  const logEl = document.getElementById("actionLog");
  if (!logEl || !frame.chosen_card || frame.chosen_card === "WAIT") return;
  const tag =
    frame.mode === "real"
      ? frame.executed
        ? '<span class="tag-live">[LIVE]</span> '
        : '<span class="tag-dry">[DRY-RUN]</span> '
      : "";
  const entry = document.createElement("div");
  entry.className = "log-entry";
  entry.innerHTML = `${tag}<strong>${escapeHtml(frame.chosen_card)}</strong> → (${frame.tile_x}, ${frame.tile_y}) · ${frame.latency_ms} ms`;
  logEl.prepend(entry);
  while (logEl.children.length > 25) {
    logEl.removeChild(logEl.lastChild);
  }
}

/**
 * Update all HUD indicators, meters, match score, and accessible summaries.
 * @param {Record<string, any>} frame
 */
export function updateDockAndHUD(frame) {
  const setTxt = (/** @type {string} */ id, /** @type {string} */ val) => {
    const el = document.getElementById(id);
    if (el) el.textContent = val;
  };
  setTxt("allyCrowns", `BLUE ${frame.ally_crowns || 0}`);
  setTxt("enemyCrowns", `${frame.enemy_crowns || 0} RED`);
  setTxt("oppBadge", frame.mode === "real" ? "LIVE" : String(frame.opponent || "sim"));
  setTxt("ckptName", frame.checkpoint || "-");
  setTxt("paramCount", frame.param_count ? Number(frame.param_count).toLocaleString() : "-");
  setTxt("latencyMs", `${frame.latency_ms ?? "-"} ms`);

  const rem = Math.max(0, Math.round(180 - (frame.match_time || 0)));
  const mins = Math.floor(rem / 60);
  const secs = String(rem % 60).padStart(2, "0");
  setTxt("matchTimer", `${mins}:${secs}`);
  const dblEl = document.getElementById("doubleBadge");
  if (dblEl) dblEl.classList.toggle("visible", Boolean(frame.double_elixir));

  if (frame.winner !== null && frame.winner !== undefined) {
    const key = `${frame.match_time}-${frame.winner}`;
    if (appState.lastWinnerSent !== key) {
      appState.lastWinnerSent = key;
      if (frame.winner === 0) appState.wins++;
      else if (frame.winner === 1) appState.losses++;
      setTxt("liveRecord", `${appState.wins} - ${appState.losses}`);
    }
  } else {
    appState.lastWinnerSent = null;
  }

  updateHandDock(frame);
  updateCardBars(frame);
  updateActionLog(frame);
  updateHeatmapTable(frame.heatmap || []);
  updateArenaSummary(frame);
}
