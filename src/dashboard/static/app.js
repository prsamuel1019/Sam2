"use strict";

const params = new URLSearchParams(location.search);
let currentMode = params.get("mode") === "real" ? "real" : "sim";
let ws = null;
let showHeatmap = true;
let paused = false;
let autoPlay = false;
let wins = 0;
let losses = 0;
let lastWinnerSent = -2;
let allCards = [];
let defaultDeck = [];
let intentionalClose = false;
let lastDrawTs = 0;
let reconnectTimer = null;

const reducedMotionQuery = window.matchMedia("(prefers-reduced-motion: reduce)");
const canvas = document.getElementById("arenaCanvas");
const ctx = canvas.getContext("2d");

function switchMode(mode) {
  currentMode = mode;
  const tabReal = document.getElementById("tabReal");
  const tabSim = document.getElementById("tabSim");
  const panelReal = document.getElementById("panelReal");
  const panelSim = document.getElementById("panelSim");
  const isReal = mode === "real";

  tabReal.setAttribute("aria-selected", String(isReal));
  tabSim.setAttribute("aria-selected", String(!isReal));
  tabReal.setAttribute("tabindex", isReal ? "0" : "-1");
  tabSim.setAttribute("tabindex", isReal ? "-1" : "0");
  panelReal.hidden = !isReal;
  panelSim.hidden = isReal;

  document.getElementById("autoPlayBtn").classList.toggle("hidden", !isReal);
  document.getElementById("oppSelectWrap").classList.toggle("hidden", isReal);
  document.getElementById("speedSelectWrap").classList.toggle("hidden", isReal);
  connectWS();
}

function toggleAutoPlay() {
  autoPlay = !autoPlay;
  const btn = document.getElementById("autoPlayBtn");
  btn.textContent = autoPlay ? "Auto-Play ACTIVE (Click to Stop)" : "Enable Auto-Play (Dry-Run)";
  btn.className = autoPlay ? "autoplay-on" : "autoplay-off";
  btn.setAttribute("aria-pressed", String(autoPlay));
  if (ws && ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify({ action: "set_autoplay", enabled: autoPlay }));
  }
}

function toggleHeatmap() {
  showHeatmap = !showHeatmap;
  const btn = document.getElementById("heatmapBtn");
  btn.textContent = showHeatmap ? "Heatmap: ON" : "Heatmap: OFF";
  btn.className = showHeatmap ? "toggle-on" : "";
  btn.setAttribute("aria-pressed", String(showHeatmap));
}

function togglePause() {
  paused = !paused;
  const btn = document.getElementById("pauseBtn");
  btn.textContent = paused ? "Resume" : "Pause";
  btn.setAttribute("aria-pressed", String(paused));
}

async function loadDeckPicker() {
  const res = await fetch("/api/cards");
  const data = await res.json();
  allCards = data.cards;
  defaultDeck = data.default_deck;
  renderDeckSelects(data.active_deck);
  const teachSel = document.getElementById("teachCard");
  teachSel.replaceChildren();
  allCards.forEach((c) => {
    const opt = document.createElement("option");
    opt.value = c.name;
    opt.textContent = c.name;
    teachSel.appendChild(opt);
  });
}

function renderDeckSelects(active) {
  const grid = document.getElementById("deckGrid");
  grid.replaceChildren();
  for (let i = 0; i < 8; i += 1) {
    const sel = document.createElement("select");
    sel.id = `deckSlot${i}`;
    sel.setAttribute("aria-label", `Deck Card ${i + 1}`);
    allCards.forEach((c) => {
      const opt = document.createElement("option");
      opt.value = c.name;
      opt.textContent = `(${c.elixir}) ${c.name}`;
      if (c.name === active[i]) opt.selected = true;
      sel.appendChild(opt);
    });
    grid.appendChild(sel);
  }
}

function resetStarterDeck() {
  renderDeckSelects(defaultDeck);
  saveDeck();
}

async function saveDeck() {
  const deck = [];
  for (let i = 0; i < 8; i += 1) {
    deck.push(document.getElementById(`deckSlot${i}`).value);
  }
  await fetch("/api/deck", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ deck }),
  });
}

async function teachSlotCard() {
  const slot = Number(document.getElementById("teachSlot").value);
  const cardName = document.getElementById("teachCard").value;
  const res = await fetch("/api/capture_template", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ slot, card_name: cardName }),
  });
  const data = await res.json();
  document.getElementById("teachStatus").textContent = data.ok ? `Saved ${data.card_name}` : (data.error || "Failed");
}

function appendChartFigure(container, src, alt, captionText) {
  const fig = document.createElement("figure");
  const img = document.createElement("img");
  img.src = src;
  img.alt = alt;
  const cap = document.createElement("figcaption");
  cap.textContent = captionText;
  fig.append(img, cap);
  container.appendChild(fig);
}

async function loadStatus() {
  const res = await fetch("/api/status");
  const data = await res.json();
  document.getElementById("ckptName").textContent = data.checkpoint;
  document.getElementById("paramCount").textContent = `${(data.param_count / 1e6).toFixed(2)}M / 10M`;
  document.getElementById("deviceName").textContent = data.device.toUpperCase();

  const charts = document.getElementById("chartsBox");
  charts.replaceChildren();
  if (data.has_training_curves) {
    appendChartFigure(
      charts,
      `/logs/training_curves.png?t=${Date.now()}`,
      "PPO Win Rate, Episode Reward, and Policy Loss Training Curves",
      "Figure 1: PPO progression across training updates."
    );
  }
  if (data.has_baseline_chart) {
    appendChartFigure(
      charts,
      `/logs/baseline_comparison.png?t=${Date.now()}`,
      "Win Rate Comparison Across Random, Scripted, Epoch 1, BC, and PPO",
      "Figure 2: Win rate comparison against baselines."
    );
  }

  if (data.baselines && data.baselines.length) {
    const box = document.getElementById("baselineTableBox");
    box.replaceChildren();
    const tbl = document.createElement("table");
    const caption = document.createElement("caption");
    caption.textContent = "Baseline & Checkpoint Benchmark Summary";
    tbl.appendChild(caption);

    const thead = document.createElement("thead");
    const hr = document.createElement("tr");
    ["Agent", "Win Rate", "Mean Reward", "Avg Crowns", "Latency"].forEach((h) => {
      const th = document.createElement("th");
      th.scope = "col";
      th.textContent = h;
      hr.appendChild(th);
    });
    thead.appendChild(hr);
    tbl.appendChild(thead);

    const tbody = document.createElement("tbody");
    data.baselines.forEach((b) => {
      const tr = document.createElement("tr");
      const cells = [
        b.name,
        `${(b.win_rate * 100).toFixed(1)}%`,
        `${b.mean_reward >= 0 ? "+" : ""}${b.mean_reward.toFixed(2)}`,
        `${b.avg_player_crowns} - ${b.avg_enemy_crowns}`,
        `${b.mean_latency_ms} ms`,
      ];
      cells.forEach((txt, idx) => {
        const td = document.createElement("td");
        td.textContent = txt;
        if (idx === 0) td.style.fontWeight = "700";
        tr.appendChild(td);
      });
      tbody.appendChild(tr);
    });
    tbl.appendChild(tbody);
    box.appendChild(tbl);
  }
}

function drawTower(x, y, cw, ch, t) {
  const px = x * cw;
  const py = y * ch;
  const size = t.kind === "king" ? 2.2 * cw : 1.7 * cw;
  const half = size / 2;
  const isAlly = t.team === 0;
  ctx.fillStyle = "rgba(0,0,0,0.35)";
  ctx.fillRect(px - half + 2, py - half + 4, size, size);
  ctx.fillStyle = "#94a3b8";
  ctx.fillRect(px - half, py - half, size, size);
  ctx.strokeStyle = "#1e293b";
  ctx.lineWidth = 2;
  ctx.strokeRect(px - half, py - half, size, size);
  ctx.fillStyle = isAlly ? "#2563eb" : "#dc2626";
  ctx.fillRect(px - half + 4, py - half + 4, size - 8, size - 8);
  if (t.kind === "king") {
    ctx.fillStyle = "#facc15";
    ctx.font = "bold 12px sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("♛", px, py + 4);
  }
  const ratio = Math.max(0, Math.min(1, t.hp / Math.max(1, t.max_hp)));
  const bw = size + 10;
  ctx.fillStyle = "#0f172a";
  ctx.fillRect(px - bw / 2, py - half - 10, bw, 6);
  ctx.fillStyle = isAlly ? "#38bdf8" : "#f87171";
  ctx.fillRect(px - bw / 2 + 1, py - half - 9, (bw - 2) * ratio, 4);
  ctx.fillStyle = "#ffffff";
  ctx.font = "bold 9px sans-serif";
  ctx.textAlign = "center";
  ctx.fillText(t.hp, px, py - half - 13);
}

function roleGlyph(u) {
  if (u.is_flying) return "✈";
  if (u.role === "tank" || u.role === "win_con") return "🛡";
  if (u.role === "ranged") return "◎";
  if (u.role === "splash") return "✦";
  if (u.role === "swarm") return "•";
  return "⚔";
}

function drawArena(msg) {
  const W = canvas.width;
  const H = canvas.height;
  const cw = W / 18;
  const ch = H / 32;
  ctx.clearRect(0, 0, W, H);
  for (let y = 0; y < 32; y += 1) {
    for (let x = 0; x < 18; x += 1) {
      ctx.fillStyle = y < 15 ? ((x + y) % 2 === 0 ? "#1f6f3a" : "#1b6333") : ((x + y) % 2 === 0 ? "#248244" : "#20753c");
      ctx.fillRect(x * cw, y * ch, cw + 0.5, ch + 0.5);
    }
  }
  ctx.fillStyle = "rgba(217, 179, 130, 0.30)";
  ctx.fillRect(3.0 * cw, 5.5 * ch, 1.5 * cw, 21 * ch);
  ctx.fillRect(13.5 * cw, 5.5 * ch, 1.5 * cw, 21 * ch);
  ctx.fillRect(3.5 * cw, 4.0 * ch, 11.0 * cw, 1.3 * ch);
  ctx.fillRect(3.5 * cw, 26.7 * ch, 11.0 * cw, 1.3 * ch);

  const grad = ctx.createLinearGradient(0, 15 * ch, 0, 17 * ch);
  grad.addColorStop(0, "#0369a1");
  grad.addColorStop(0.5, "#0ea5e9");
  grad.addColorStop(1, "#0369a1");
  ctx.fillStyle = grad;
  ctx.fillRect(0, 15 * ch, W, 2 * ch);
  [3 * cw, 13 * cw].forEach((bx) => {
    ctx.fillStyle = "#92400e";
    ctx.fillRect(bx, 14.7 * ch, 2 * cw, 2.6 * ch);
    ctx.fillStyle = "#b45309";
    for (let p = 0; p < 5; p += 1) ctx.fillRect(bx + 2, 14.8 * ch + p * (0.5 * ch), 2 * cw - 4, 0.35 * ch);
    ctx.strokeStyle = "#451a03";
    ctx.lineWidth = 2;
    ctx.strokeRect(bx, 14.7 * ch, 2 * cw, 2.6 * ch);
  });

  if (showHeatmap && msg.heatmap) {
    let maxP = 0.001;
    for (let y = 0; y < 32; y += 1) for (let x = 0; x < 18; x += 1) maxP = Math.max(maxP, msg.heatmap[y][x]);
    for (let y = 0; y < 32; y += 1) {
      for (let x = 0; x < 18; x += 1) {
        const p = msg.heatmap[y][x] / maxP;
        if (p > 0.10) {
          ctx.fillStyle = `rgba(250, 204, 21, ${(p * 0.65).toFixed(2)})`;
          ctx.fillRect(x * cw + 1, y * ch + 1, cw - 2, ch - 2);
        }
      }
    }
  }

  (msg.towers || []).forEach((t) => { if (t.hp > 0) drawTower(t.x, t.y, cw, ch, t); });
  (msg.spells || []).forEach((sp) => {
    ctx.beginPath();
    ctx.arc((sp.x + 0.5) * cw, (sp.y + 0.5) * ch, sp.radius * cw, 0, Math.PI * 2);
    ctx.fillStyle = sp.name === "Arrows" ? "rgba(56, 189, 248, 0.25)" : "rgba(249, 115, 22, 0.32)";
    ctx.fill();
    ctx.strokeStyle = sp.name === "Arrows" ? "#38bdf8" : "#fb923c";
    ctx.lineWidth = 2;
    ctx.stroke();
  });

  (msg.units || []).forEach((u) => {
    if (u.target_pos) {
      ctx.save();
      ctx.setLineDash([3, 3]);
      ctx.strokeStyle = u.team === 0 ? "rgba(96,165,250,0.45)" : "rgba(248,113,113,0.45)";
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.moveTo((u.x + 0.5) * cw, (u.y + 0.5) * ch);
      ctx.lineTo((u.target_pos[0] + 0.5) * cw, (u.target_pos[1] + 0.5) * ch);
      ctx.stroke();
      ctx.restore();
    }
  });

  (msg.units || []).forEach((u) => {
    const ux = (u.x + 0.5) * cw;
    const uy = (u.y + 0.5) * ch;
    const isAlly = u.team === 0;
    const r = u.role === "tank" ? 11 : (u.role === "swarm" ? 6 : 8.5);
    if (u.deploying) {
      ctx.beginPath();
      ctx.arc(ux, uy, r + 5, 0, Math.PI * 2);
      ctx.strokeStyle = "rgba(253, 224, 71, 0.85)";
      ctx.lineWidth = 2;
      ctx.stroke();
    }
    ctx.beginPath();
    ctx.arc(ux, uy, r, 0, Math.PI * 2);
    ctx.fillStyle = isAlly ? "#2563eb" : "#dc2626";
    ctx.globalAlpha = u.deploying ? 0.65 : 1.0;
    ctx.fill();
    ctx.globalAlpha = 1.0;
    ctx.strokeStyle = u.is_flying ? "#fef08a" : "#ffffff";
    ctx.lineWidth = 1.6;
    ctx.stroke();
    ctx.fillStyle = "#ffffff";
    ctx.font = "9px sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(roleGlyph(u), ux, uy + 3);
    if (u.max_hp > 0) {
      const hpPct = Math.max(0, Math.min(1, u.hp / u.max_hp));
      ctx.fillStyle = "#0f172a";
      ctx.fillRect(ux - 11, uy - r - 6, 22, 4);
      ctx.fillStyle = isAlly ? "#60a5fa" : "#f87171";
      ctx.fillRect(ux - 10, uy - r - 5, 20 * hpPct, 2);
    }
    if (u.role !== "swarm") {
      ctx.fillStyle = "#ffffff";
      ctx.font = "9px sans-serif";
      ctx.fillText(u.name, ux, uy + r + 10);
    }
  });

  if (msg.card_action < 4) {
    const tx = (msg.tile_x + 0.5) * cw;
    const ty = (msg.tile_y + 0.5) * ch;
    ctx.strokeStyle = "#fde047";
    ctx.lineWidth = 2.5;
    ctx.strokeRect(msg.tile_x * cw, msg.tile_y * ch, cw, ch);
    ctx.beginPath();
    ctx.arc(tx, ty, 12, 0, Math.PI * 2);
    ctx.stroke();
  }
}

function updateDockAndHUD(msg) {
  document.getElementById("ckptName").textContent = msg.checkpoint;
  document.getElementById("paramCount").textContent = `${(msg.param_count / 1e6).toFixed(2)}M / 10M`;
  document.getElementById("latencyMs").textContent = `${msg.latency_ms} ms`;
  document.getElementById("oppBadge").textContent =
    msg.mode === "real" ? (msg.window_found ? `LIVE (${(msg.units || []).length} units)` : "NO WIN") : (msg.opponent_policy || "sim");

  if (msg.crowns) {
    document.getElementById("allyCrowns").textContent = `BLUE ${msg.crowns[0]}`;
    document.getElementById("enemyCrowns").textContent = `${msg.crowns[1]} RED`;
  }
  if (msg.winner !== undefined && msg.winner !== -2 && lastWinnerSent === -2) {
    if (msg.winner === 0) wins += 1;
    else if (msg.winner === 1) losses += 1;
    document.getElementById("liveRecord").textContent = `${wins} - ${losses}`;
  }
  lastWinnerSent = msg.winner ?? -2;

  const rem = Math.max(0, Math.round(msg.time_remaining ?? 180));
  const mm = String(Math.floor(rem / 60)).padStart(2, "0");
  const ss = String(rem % 60).padStart(2, "0");
  document.getElementById("matchTimer").textContent = `${mm}:${ss}`;
  document.getElementById("doubleBadge").classList.toggle("visible", Boolean(msg.is_double_elixir));

  const elixirVal = Math.floor(msg.elixir);
  document.getElementById("elixirNum").textContent = String(elixirVal);
  document.getElementById("elixirBar").style.width = `${Math.min(100, msg.elixir * 10)}%`;
  document.getElementById("elixirTrack").setAttribute("aria-valuenow", String(elixirVal));

  const handRow = document.getElementById("handRow");
  handRow.replaceChildren();
  const nextDiv = document.createElement("div");
  nextDiv.className = "next-card";
  const nextLbl = document.createElement("div");
  nextLbl.textContent = "NEXT";
  const nextName = document.createElement("strong");
  nextName.style.color = "#f8fafc";
  nextName.textContent = msg.next_card || "-";
  nextDiv.append(nextLbl, nextName);
  handRow.appendChild(nextDiv);

  const meta = msg.hand_meta || [];
  const probs = msg.card_probs || [];
  const ready = msg.ready || [true, true, true, true];
  for (let i = 0; i < 4; i += 1) {
    const card = meta[i] || { name: `Slot ${i + 1}`, elixir: 0, role: "-" };
    const isReady = ready[i] !== false;
    const slotDiv = document.createElement("div");
    slotDiv.className = `card-slot ${msg.card_action === i ? "active-play" : ""} ${!isReady ? "unaffordable" : ""}`;

    const costDiv = document.createElement("div");
    costDiv.className = "card-cost";
    costDiv.textContent = String(card.elixir);

    const nameDiv = document.createElement("div");
    nameDiv.className = "card-name";
    nameDiv.textContent = card.name;

    const stateDiv = document.createElement("div");
    stateDiv.className = `card-state ${isReady ? "ready" : "timeout"}`;
    stateDiv.textContent = isReady ? "READY" : "TIMEOUT";

    const confDiv = document.createElement("div");
    confDiv.className = "card-conf";
    confDiv.textContent = `${Math.round((probs[i] || 0) * 100)}%`;

    slotDiv.append(costDiv, nameDiv, stateDiv, confDiv);
    handRow.appendChild(slotDiv);
  }

  const cardBars = document.getElementById("cardBars");
  cardBars.replaceChildren();
  const labels = [...(msg.hand || ["Slot 1", "Slot 2", "Slot 3", "Slot 4"]), "WAIT (Save Elixir)"];
  labels.forEach((lbl, i) => {
    const pct = Math.round((probs[i] || 0) * 100);
    const col = i === 4 ? "#64748b" : (i === msg.card_action ? "#22c55e" : "#3b82f6");
    const row = document.createElement("div");
    row.className = "bar-row";
    const lDiv = document.createElement("div");
    lDiv.className = "bar-label";
    lDiv.textContent = lbl;
    const trk = document.createElement("div");
    trk.className = "bar-track";
    const fl = document.createElement("div");
    fl.className = "bar-fill";
    fl.style.width = `${pct}%`;
    fl.style.background = col;
    trk.appendChild(fl);
    const pDiv = document.createElement("div");
    pDiv.className = "bar-pct";
    pDiv.textContent = `${pct}%`;
    row.append(lDiv, trk, pDiv);
    cardBars.appendChild(row);
  });

  if (msg.card_action < 4) {
    const logBox = document.getElementById("actionLog");
    const cName = msg.hand[msg.card_action];
    const pct = Math.round((probs[msg.card_action] || 0) * 100);
    const line = document.createElement("div");
    line.className = "log-play";
    const prefix = msg.mode === "real" ? (msg.auto_play ? (msg.executed ? "CLICK" : "SKIP") : "DRY") : "PLAY";
    line.textContent = `[${mm}:${ss}] ${prefix} ${cName} @ (${msg.tile_x}, ${msg.tile_y}) | ${pct}% | ${msg.latency_ms}ms`;
    logBox.prepend(line);
    while (logBox.children.length > 30) logBox.removeChild(logBox.lastChild);
  }
}

function connectWS() {
  if (reconnectTimer) {
    clearTimeout(reconnectTimer);
    reconnectTimer = null;
  }
  if (ws) {
    intentionalClose = true;
    ws.close();
  }
  const opp = document.getElementById("oppSelect").value;
  const spd = document.getElementById("speedSelect").value;
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const socket = new WebSocket(`${proto}://${location.host}/ws/battle?mode=${currentMode}&opponent=${opp}&speed=${spd}&dry_run=${!autoPlay}`);
  ws = socket;

  const wsAlert = document.getElementById("wsAlert");
  const wsAlertText = document.getElementById("wsAlertText");
  const wsAnnounce = document.getElementById("wsAnnounce");

  socket.onopen = () => {
    intentionalClose = false;
    wsAlert.classList.add("hidden");
    const modeLabel = currentMode === "real" ? "Real Clash Royale Mirror" : "AI Simulator Arena";
    wsAnnounce.textContent = `Stream started in ${modeLabel} mode.`;
    if (currentMode === "real") {
      socket.send(JSON.stringify({ action: "set_autoplay", enabled: autoPlay }));
    }
  };

  socket.onerror = () => {
    if (ws !== socket || intentionalClose) return;
    wsAlertText.textContent = "Connection lost. Press Retry Connection to reconnect.";
    wsAlert.classList.remove("hidden");
  };

  socket.onclose = () => {
    if (ws !== socket || intentionalClose) return;
    wsAlertText.textContent = "Connection lost. Reconnecting...";
    wsAlert.classList.remove("hidden");
    reconnectTimer = setTimeout(() => {
      if (!intentionalClose && ws === socket) connectWS();
    }, 1500);
  };

  socket.onmessage = (ev) => {
    if (paused) return;
    const msg = JSON.parse(ev.data);
    const now = performance.now();
    if (!reducedMotionQuery.matches || now - lastDrawTs >= 400) {
      drawArena(msg);
      lastDrawTs = now;
    }
    updateDockAndHUD(msg);
  };
}

function bindEvents() {
  const tabReal = document.getElementById("tabReal");
  const tabSim = document.getElementById("tabSim");
  const tabs = [tabReal, tabSim];
  tabReal.addEventListener("click", () => switchMode("real"));
  tabSim.addEventListener("click", () => switchMode("sim"));

  tabs.forEach((tab, idx) => {
    tab.addEventListener("keydown", (e) => {
      let targetTab = null;
      if (e.key === "ArrowRight") targetTab = tabs[(idx + 1) % tabs.length];
      else if (e.key === "ArrowLeft") targetTab = tabs[(idx - 1 + tabs.length) % tabs.length];
      else if (e.key === "Home") targetTab = tabs[0];
      else if (e.key === "End") targetTab = tabs[tabs.length - 1];
      if (targetTab) {
        e.preventDefault();
        targetTab.focus();
        targetTab.click();
      }
    });
  });

  document.getElementById("autoPlayBtn").addEventListener("click", toggleAutoPlay);
  document.getElementById("heatmapBtn").addEventListener("click", toggleHeatmap);
  document.getElementById("pauseBtn").addEventListener("click", togglePause);
  document.getElementById("reconnectBtn").addEventListener("click", connectWS);
  document.getElementById("wsRetryBtn").addEventListener("click", connectWS);
  document.getElementById("resetDeckBtn").addEventListener("click", resetStarterDeck);
  document.getElementById("saveDeckBtn").addEventListener("click", saveDeck);
  document.getElementById("teachBtn").addEventListener("click", teachSlotCard);

  document.addEventListener("keydown", (e) => {
    if (e.target.tagName === "SELECT" || e.target.tagName === "INPUT") return;
    if (e.key.toLowerCase() === "h") toggleHeatmap();
    else if (e.key.toLowerCase() === "p") togglePause();
  });
}

bindEvents();
loadStatus();
loadDeckPicker();
switchMode(currentMode);
