// @ts-check
/**
 * JSDoc typedefs mirroring src/dashboard/schemas.py for strict TypeScript checkJs.
 */

/**
 * @typedef {{
 *   name: string,
 *   elixir: number,
 *   role: string,
 *   card_type: string,
 *   is_flying: boolean,
 * }} HandCardMeta
 */

/**
 * @typedef {{
 *   team: number,
 *   name: string,
 *   role: string,
 *   is_flying: boolean,
 *   x: number,
 *   y: number,
 *   hp: number,
 *   max_hp: number,
 *   target_pos?: [number, number] | null,
 * }} UnitFrame
 */

/**
 * @typedef {{
 *   team: number,
 *   kind: string,
 *   x: number,
 *   y: number,
 *   hp: number,
 *   max_hp: number,
 *   active?: boolean,
 * }} TowerFrame
 */

/**
 * @typedef {{
 *   team: number,
 *   name: string,
 *   x: number,
 *   y: number,
 *   radius: number,
 * }} SpellFrame
 */

/**
 * @typedef {{
 *   mode?: string,
 *   window_title?: string,
 *   window_found?: boolean,
 *   auto_play?: boolean,
 *   checkpoint?: string,
 *   param_count?: number,
 *   latency_ms?: number,
 *   elixir?: number,
 *   match_time?: number,
 *   time_remaining?: number,
 *   is_double_elixir?: boolean,
 *   opponent_policy?: string,
 *   hand?: string[],
 *   hand_meta?: HandCardMeta[],
 *   ready?: boolean[],
 *   next_card?: string,
 *   card_action?: number,
 *   tile_x?: number,
 *   tile_y?: number,
 *   executed?: boolean,
 *   card_probs?: number[],
 *   heatmap?: number[][],
 *   units?: UnitFrame[],
 *   spells?: SpellFrame[],
 *   towers?: TowerFrame[],
 *   crowns?: number[],
 *   winner?: number,
 *   error?: string,
 * }} ArenaFrame
 */

/**
 * @typedef {{
 *   name: string,
 *   win_rate: number,
 *   mean_crowns?: number,
 *   avg_player_crowns?: number,
 *   mean_reward: number,
 * }} BaselineEntry
 */

/**
 * @typedef {{
 *   checkpoint: string,
 *   param_count: number,
 *   device: string,
 *   has_training_curves?: boolean,
 *   has_baseline_chart?: boolean,
 *   charts?: { training_curves?: boolean, baseline_comparison?: boolean },
 *   baselines?: BaselineEntry[],
 *   baseline_eval?: Record<string, BaselineEntry>,
 * }} StatusResponse
 */

/**
 * @typedef {{
 *   name: string,
 *   elixir: number,
 *   role?: string,
 *   card_type?: string,
 * }} CardSummary
 */

/**
 * @typedef {{
 *   cards: CardSummary[],
 *   default_deck: string[],
 *   active_deck: string[],
 * }} CardsResponse
 */

/**
 * @typedef {{
 *   status?: string,
 *   ok?: boolean,
 *   error?: string,
 *   card_name?: string,
 * }} ApiMutationResponse
 */

export {};
