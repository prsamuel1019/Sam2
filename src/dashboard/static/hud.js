// @ts-check
/**
 * HUD, hand dock, deck selector grid, confidence meters, and tactical decision log.
 */

import { updateArenaSummary, updateHeatmapTable } from "./a11y.js";
import { appState } from "./state.js";

/**
 * Populate the 8 deck slot <select> controls in #deckGrid.
 * @param {string[]} activeDeck
 */
export function renderDeckSelects(activeDeck) {
  const grid = document.getElementById("deckGrid");
  if (!grid) return;
  const selects = [];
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
    selects.push(sel);
  }
  grid.replaceChildren(...selects);
}

/**
 * Render the 4-card hand + next card preview and elixir progressbar.
 * @param {Record<string, any>} frame
 */
function updateHandDock(frame) {
  const handRow = document.getElementById("handRow");
  if (handRow) {
    const nextBox = document.createElement("div");
    nextBox.className = "next-card";
    const nextLabel = document.createElement("span");
    nextLabel.textContent = "NEXT";
    const nextName = document.createElement("strong");
    nextName.textContent = String(frame.next_card || "-");
    nextBox.append(nextLabel, nextName);

    const nodes = [nextBox];
    (frame.hand || []).forEach((/** @type {any} */ card, /** @type {number} */ idx) => {
      const slot = document.createElement("div");
      slot.className = `card-slot${frame.chosen_slot === idx ? " active-play" : ""}${card.affordable ? "" : " unaffordable"}`;
      const cost = document.createElement("div");
      cost.className = "card-cost";
      cost.textContent = String(card.cost);
      const name = document.createElement("div");
      name.className = "card-name";
      name.textContent = String(card.name);
      slot.append(cost, name);
      nodes.push(slot);
    });
    handRow.replaceChildren(...nodes);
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
  const rows = (frame.card_probs || []).map((/** @type {number} */ p, /** @type {number} */ idx) => {
    const pct = Math.round(p * 100);
    const labelText = String(labels[idx] || `Slot ${idx + 1}`);
    const row = document.createElement("div");
    row.className = "bar-row";
    const lbl = document.createElement("div");
    lbl.className = "bar-label";
    lbl.textContent = labelText;
    const track = document.createElement("div");
    track.className = "bar-track";
    track.setAttribute("role", "meter");
    track.setAttribute("aria-label", `${labelText} confidence`);
    track.setAttribute("aria-valuemin", "0");
    track.setAttribute("aria-valuemax", "100");
    track.setAttribute("aria-valuenow", String(pct));
    const fill = document.createElement("div");
    fill.className = "bar-fill";
    fill.style.width = `${pct}%`;
    track.appendChild(fill);
    const pctEl = document.createElement("div");
    pctEl.className = "bar-pct";
    pctEl.textContent = `${pct}%`;
    row.append(lbl, track, pctEl);
    return row;
  });
  barsEl.replaceChildren(...rows);
}

/**
 * Append a new non-WAIT play event to #actionLog.
 * @param {Record<string, any>} frame
 */
function updateActionLog(frame) {
  const logEl = document.getElementById("actionLog");
  if (!logEl || !frame.chosen_card || frame.chosen_card === "WAIT") return;
  const entry = document.createElement("div");
  entry.className = "log-entry";
  if (frame.mode === "real") {
    const tag = document.createElement("span");
    tag.className = frame.executed ? "tag-live" : "tag-dry";
    tag.textContent = frame.executed ? "[LIVE] " : "[DRY-RUN] ";
    entry.appendChild(tag);
  }
  const cardEl = document.createElement("strong");
  cardEl.textContent = String(frame.chosen_card);
  entry.appendChild(cardEl);
  entry.appendChild(document.createTextNode(` → (${frame.tile_x}, ${frame.tile_y}) · ${frame.latency_ms} ms`));
  logEl.prepend(entry);
  while (logEl.children.length > 25 && logEl.lastChild) {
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
