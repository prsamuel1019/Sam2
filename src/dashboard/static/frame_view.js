// @ts-check
/**
 * Canonical accessors mapping backend ArenaFrame fields (src/dashboard/schemas.py)
 * to UI display values.
 */

const WAIT_CARD_ACTION = 4;

/**
 * Return the chosen card name or "WAIT" from ArenaFrame.
 * @param {import("./types.js").ArenaFrame} frame
 * @returns {string}
 */
export function chosenCard(frame) {
  const slot = Number(frame.card_action ?? WAIT_CARD_ACTION);
  if (slot === WAIT_CARD_ACTION || slot < 0 || slot >= WAIT_CARD_ACTION) {
    return "WAIT";
  }
  const hand = frame.hand || [];
  return hand[slot] || `Slot ${slot + 1}`;
}

/**
 * Return active hand slot index (0..3) or -1 when WAIT.
 * @param {import("./types.js").ArenaFrame} frame
 * @returns {number}
 */
export function chosenSlot(frame) {
  const slot = Number(frame.card_action ?? WAIT_CARD_ACTION);
  return slot >= 0 && slot < WAIT_CARD_ACTION ? slot : -1;
}

/**
 * Return [allyCrowns, enemyCrowns] from ArenaFrame.crowns.
 * @param {import("./types.js").ArenaFrame} frame
 * @returns {[number, number]}
 */
export function crowns(frame) {
  const c = frame.crowns || [0, 0];
  return [Number(c[0] || 0), Number(c[1] || 0)];
}

/**
 * Return true when an entity or tower belongs to the player (team === 0).
 * @param {{ team: number }} entity
 * @returns {boolean}
 */
export function isAlly(entity) {
  return entity.team === 0;
}

/**
 * Return true when a tower is a King Tower.
 * @param {import("./types.js").TowerFrame} tower
 * @returns {boolean}
 */
export function isKing(tower) {
  return tower.kind === "king";
}

/**
 * Return true when double elixir is active.
 * @param {import("./types.js").ArenaFrame} frame
 * @returns {boolean}
 */
export function isDoubleElixir(frame) {
  return Boolean(frame.is_double_elixir);
}

/**
 * Return opponent policy label or "LIVE" in real mode.
 * @param {import("./types.js").ArenaFrame} frame
 * @returns {string}
 */
export function opponentLabel(frame) {
  return frame.mode === "real" ? "LIVE" : String(frame.opponent_policy || "sim");
}

/**
 * Return remaining match seconds.
 * @param {import("./types.js").ArenaFrame} frame
 * @returns {number}
 */
export function timeRemaining(frame) {
  if (typeof frame.time_remaining === "number") {
    return Math.max(0, Math.round(frame.time_remaining));
  }
  return Math.max(0, Math.round(180 - Number(frame.match_time || 0)));
}

/**
 * Build normalized 4-slot hand descriptors from hand, hand_meta, and ready arrays.
 * @param {import("./types.js").ArenaFrame} frame
 * @returns {Array<{ name: string, cost: number, affordable: boolean }>}
 */
export function handSlots(frame) {
  const hand = frame.hand || [];
  const meta = frame.hand_meta || [];
  const ready = frame.ready || [];
  return hand.map((name, idx) => ({
    name: String(meta[idx]?.name || name || "-"),
    cost: Number(meta[idx]?.elixir ?? 0),
    affordable: Boolean(ready[idx]),
  }));
}
