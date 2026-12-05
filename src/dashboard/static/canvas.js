// @ts-check
/**
 * 18x32 Clash Royale tactical arena & placement heatmap Canvas 2D renderer.
 * Includes color-blind shape cues: Ally = Circle, Enemy = Diamond.
 */

import { chosenCard, isAlly, isKing } from "./frame_view.js";
import { reducedMotionQuery } from "./state.js";

const COLS = 18;
const ROWS = 32;

/**
 * Draw arena turf, river, bridges, and dashed lane guides.
 * @param {CanvasRenderingContext2D} ctx
 * @param {number} width
 * @param {number} height
 * @param {number} cellW
 * @param {number} cellH
 */
function drawTurfAndRiver(ctx, width, height, cellW, cellH) {
  ctx.clearRect(0, 0, width, height);
  for (let r = 0; r < ROWS; r++) {
    for (let c = 0; c < COLS; c++) {
      ctx.fillStyle = (r + c) % 2 === 0 ? "#1f7a3d" : "#1a6b34";
      ctx.fillRect(c * cellW, r * cellH, cellW, cellH);
    }
  }
  ctx.fillStyle = "#0ea5e9";
  ctx.fillRect(0, 14.5 * cellH, width, 2.0 * cellH);
  ctx.fillStyle = "#b45309";
  ctx.fillRect(2.5 * cellW, 14.2 * cellH, 2.0 * cellW, 2.6 * cellH);
  ctx.fillRect(13.5 * cellW, 14.2 * cellH, 2.0 * cellW, 2.6 * cellH);
  ctx.strokeStyle = "rgba(255,255,255,0.22)";
  ctx.setLineDash([4, 4]);
  ctx.beginPath();
  ctx.moveTo(width / 2, 0);
  ctx.lineTo(width / 2, height);
  ctx.stroke();
  ctx.setLineDash([]);
}

/**
 * Overlay spatial 18x32 placement heatmap cells onto the arena.
 * @param {CanvasRenderingContext2D} ctx
 * @param {number[][]} heatmap
 * @param {number} cellW
 * @param {number} cellH
 */
function drawHeatmapOverlay(ctx, heatmap, cellW, cellH) {
  for (let y = 0; y < ROWS; y++) {
    for (let x = 0; x < COLS; x++) {
      const val = heatmap[y]?.[x] || 0;
      if (val > 0.08) {
        ctx.fillStyle = `rgba(250, 204, 21, ${Math.min(0.65, val * 0.72)})`;
        ctx.fillRect(x * cellW, y * cellH, cellW, cellH);
      }
    }
  }
}

/**
 * Render one Princess or King tower with HP bar.
 * @param {CanvasRenderingContext2D} ctx
 * @param {import("./types.js").TowerFrame} tower
 * @param {number} cellW
 * @param {number} cellH
 */
function drawTower(ctx, tower, cellW, cellH) {
  const px = tower.x * cellW;
  const py = tower.y * cellH;
  const size = isKing(tower) ? cellW * 2.2 : cellW * 1.7;
  const ally = isAlly(tower);
  ctx.fillStyle = tower.hp > 0 ? (ally ? "#2563eb" : "#dc2626") : "#334155";
  ctx.strokeStyle = "#f8fafc";
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.roundRect(px - size / 2, py - size / 2, size, size, 5);
  ctx.fill();
  ctx.stroke();
  if (tower.hp <= 0) return;

  const pct = Math.max(0, Math.min(1, tower.hp / tower.max_hp));
  const barW = size + 6;
  ctx.fillStyle = "#0f172a";
  ctx.fillRect(px - barW / 2, py - size / 2 - 8, barW, 5);
  ctx.fillStyle = ally ? "#60a5fa" : "#f87171";
  ctx.fillRect(px - barW / 2, py - size / 2 - 8, barW * pct, 5);
}

/**
 * Return compact glyph for a unit tactical role.
 * @param {string} role
 * @returns {string}
 */
function roleGlyph(role) {
  if (role === "tank" || role === "building") return "T";
  if (role === "ranged") return "R";
  if (role === "air") return "A";
  if (role === "swarm") return "S";
  if (role === "win_con") return "W";
  return "M";
}

/**
 * Draw color-blind accessible unit marker (Circle for Ally, Diamond for Enemy).
 * @param {CanvasRenderingContext2D} ctx
 * @param {import("./types.js").UnitFrame} unit
 * @param {number} cellW
 * @param {number} cellH
 */
function drawUnit(ctx, unit, cellW, cellH) {
  const px = unit.x * cellW;
  const py = unit.y * cellH;
  const rad = unit.role === "tank" || unit.role === "win_con" ? 8.5 : 6.5;
  const ally = isAlly(unit);
  ctx.fillStyle = ally ? "#3b82f6" : "#ef4444";
  ctx.strokeStyle = unit.is_flying ? "#fde047" : "#ffffff";
  ctx.lineWidth = unit.is_flying ? 2.2 : 1.3;
  ctx.beginPath();
  if (ally) {
    ctx.arc(px, py, rad, 0, Math.PI * 2);
  } else {
    ctx.moveTo(px, py - rad - 1);
    ctx.lineTo(px + rad + 1, py);
    ctx.lineTo(px, py + rad + 1);
    ctx.lineTo(px - rad - 1, py);
    ctx.closePath();
  }
  ctx.fill();
  ctx.stroke();

  ctx.fillStyle = "#ffffff";
  ctx.font = "bold 8px sans-serif";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(roleGlyph(unit.role), px, py + 0.5);
}

/**
 * Render the complete 18x32 arena frame onto #arenaCanvas.
 * @param {import("./types.js").ArenaFrame} frame
 * @param {boolean} showHeatmap
 */
export function drawArena(frame, showHeatmap) {
  const canvas = /** @type {HTMLCanvasElement | null} */ (document.getElementById("arenaCanvas"));
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  const cellW = canvas.width / COLS;
  const cellH = canvas.height / ROWS;
  drawTurfAndRiver(ctx, canvas.width, canvas.height, cellW, cellH);

  if (showHeatmap && frame.heatmap) {
    drawHeatmapOverlay(ctx, frame.heatmap, cellW, cellH);
  }
  (frame.towers || []).forEach((t) => drawTower(ctx, t, cellW, cellH));
  (frame.units || []).forEach((u) => drawUnit(ctx, u, cellW, cellH));

  const card = chosenCard(frame);
  if (card !== "WAIT" && frame.tile_x !== undefined && frame.tile_y !== undefined && frame.tile_x >= 0) {
    const tx = (frame.tile_x + 0.5) * cellW;
    const ty = (frame.tile_y + 0.5) * cellH;
    const pulse = reducedMotionQuery.matches ? 1 : 0.7 + 0.3 * Math.sin(Date.now() / 120);
    ctx.strokeStyle = `rgba(253, 224, 71, ${pulse})`;
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.arc(tx, ty, 14, 0, Math.PI * 2);
    ctx.stroke();
  }
}
