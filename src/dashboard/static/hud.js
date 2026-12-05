// @ts-check
/**
 * HUD, hand dock, deck selector grid, confidence meters, and tactical decision log.
 */

import { updateArenaSummary, updateHeatmapTable } from "./a11y.js";
import {
  chosenCard,
  chosenSlot,
  crowns,
  handSlots,
  isDoubleElixir,
  opponentLabel,
  timeRemaining,
} from "./frame_view.js";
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
 * @param {import("./types.js").ArenaFrame} frame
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

    const activeSlot = chosenSlot(frame);
    const nodes = [nextBox];
    handSlots(frame).forEach((card, idx) => {
      const slot = document.createElement("div");
      slot.className = `card-slot${activeSlot === idx ? " active-play" : ""}${card.affordable ? "" : " unaffordable"}`;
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
 * @param {import("./types.js").ArenaFrame} frame
 */
function updateCardBars(frame) {
  const barsEl = document.getElementById("cardBars");
  if (!barsEl) return;
  const labels = (frame.hand || []).concat(["WAIT"]);
  const rows = (frame.card_probs || []).map((p, idx) => {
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
 * @param {import("./types.js").ArenaFrame} frame
 */
function updateActionLog(frame) {
  const logEl = document.getElementById("actionLog");
  const card = chosenCard(frame);
  if (!logEl || card === "WAIT") return;
  const entry = document.createElement("div");
  entry.className = "log-entry";
  if (frame.mode === "real") {
    const tag = document.createElement("span");
    tag.className = frame.executed ? "tag-live" : "tag-dry";
    tag.textContent = frame.executed ? "[LIVE] " : "[DRY-RUN] ";
    entry.appendChild(tag);
  }
  const cardEl = document.createElement("strong");
  cardEl.textContent = card;
  entry.appendChild(cardEl);
  entry.appendChild(
    document.createTextNode(` → (${frame.tile_x}, ${frame.tile_y}) · ${frame.latency_ms} ms`),
  );
  logEl.prepend(entry);
  while (logEl.children.length > 25 && logEl.lastChild) {
    logEl.removeChild(logEl.lastChild);
  }
}

/**
 * Update all HUD indicators, meters, match score, and accessible summaries.
 * @param {import("./types.js").ArenaFrame} frame
 */
export function updateDockAndHUD(frame) {
  const setTxt = (/** @type {string} */ id, /** @type {string} */ val) => {
    const el = document.getElementById(id);
    if (el) el.textContent = val;
  };
  const [allyCrowns, enemyCrowns] = crowns(frame);
  setTxt("allyCrowns", `BLUE ${allyCrowns}`);
  setTxt("enemyCrowns", `${enemyCrowns} RED`);
  setTxt("oppBadge", opponentLabel(frame));
  setTxt("ckptName", frame.checkpoint || "-");
  setTxt("paramCount", frame.param_count ? Number(frame.param_count).toLocaleString() : "-");
  setTxt("latencyMs", `${frame.latency_ms ?? "-"} ms`);

  const rem = timeRemaining(frame);
  const mins = Math.floor(rem / 60);
  const secs = String(rem % 60).padStart(2, "0");
  setTxt("matchTimer", `${mins}:${secs}`);
  const dblEl = document.getElementById("doubleBadge");
  if (dblEl) dblEl.classList.toggle("visible", isDoubleElixir(frame));

  if (frame.winner !== undefined && frame.winner >= -1) {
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
