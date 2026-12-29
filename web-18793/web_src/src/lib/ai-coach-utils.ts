import { liveScore } from './live-score';
import type { ReferenceCard } from './reference-types';
import { isArkos20Backend, isGpuLocked, type RuntimeHealthMetadata } from './room-options';
import {
  label,
  type AnalysisKeyMoment,
  type Envelope,
  type ExecutedAction,
  type ExerciseState,
  type HintCandidateMeta,
  type State,
  type TrainingAnalysis,
  type TrainingHint,
} from './types';
import type {
  ActiveSequence,
  CoachBudgetMode,
  CoachFeedbackGrade,
  CoachMode,
  CompletedSequenceEval,
  SequenceStepRecord,
  WinrateMoveGrade,
} from './ai-coach-store.svelte';

export interface CandidateMetaView {
  pyKey: string | null;
  priorProbPct: number | null;
  evalProbPct: number | null;
  scoreKind: string | null;
  searched: boolean;
  searchQ: number | null;
  searchWinPct: number | null;
}

export interface RootWinrateInfo {
  winrate: number | null;
  rootSearchWinPct: number | null;
  rootSearchQ: number | null;
  searched: boolean;
  headSource: string | null;
  expectedRank: number | null;
  nPlayers: number | null;
  vMgnMean: number | null;
  remTurnsHat: number | null;
  remBreaksHat: number | null;
}

export interface RecommendationMeta {
  policyProbPct: number | null;
  winPct: number | null;
  expRank: number | null;
  valueEstimate: number | null;
}

export interface CoachTop1Target {
  actionKind: string | null;
  cardIds: string[];
  label: string;
}

export interface EvaluatedMoveFeedback {
  grade: CoachFeedbackGrade;
  chosenSummary: string;
  topSummary: string;
  scoreGap?: number;
}

export type TempoStage = '开局构筑' | '中盘提速' | '保护冲刺' | '终局收官';

export interface TempoDiagnosis {
  stage: TempoStage;
  myScore: number;
  bestOppScore: number;
  scoreDiff: number;
  absDiff: number;
  statusLabel: '领先' | '落后' | '均势';
  diffText: string;
  breakLeft: number;
  breakProgress: number;
  breakLimit: number;
}

export interface TurningPointItem {
  key: string;
  seq: number;
  turn: number;
  kindLabel: string;
  qualityLabel: string;
  winBefore: number | null;
  winAfter: number | null;
  winDelta: number | null;
  chosen: string;
  suggested: string;
  takeaway: string;
}

export type AnalysisEntry = TrainingAnalysis['entries'][number];
export type HintRecommendation = TrainingHint['recommendations'][number];

const ACTION_KINDS = ['animals', 'build', 'cards', 'association', 'sponsors'] as const;
type RootActionKind = (typeof ACTION_KINDS)[number];

/**
 * Exact Go <-> Python translation tables verified against `runtime/tools/py_room_worker.py` (L108-140).
 */
const GO_TO_PY_UNIVERSITY: Record<string, string> = {
  reputation: 'science_rep',
  science: 'science2',
  hand: 'hand',
};

const GO_TO_PY_TILE: Record<string, string> = {
  money_10: 'money10',
  x_tokens_3: 'xtoken3',
  reputation_2: 'reputation2',
  university_1: 'university',
  partner_zoo_1: 'partner_zoo',
  standard_enclosure_3: 'enclosure3',
  draw_cards_3: 'cards3',
  multiplier_1: 'multiplier',
  marketing: 'sponsor',
};

const EXCHANGE_MAP: Record<string, string> = {
  xForMoney: 'x_for_money',
  xToMoney: 'x_for_money',
  moneyForX: 'money_for_x',
  moneyToX: 'money_for_x',
  xToReputation: 'x_for_reputation',
  xForReputation: 'x_for_reputation',
  moneyToReputation: 'money_for_reputation',
  moneyForReputation: 'money_for_reputation',
};

const RECOGNIZED_PY_VERBS = new Set([
  'act',
  'xtoken',
  'harbor',
  'return_stored',
  'use_track_tile',
  'repeat',
  'repeat_action',
  'extra_action',
  'gain',
  'draw',
  'unused_project',
  'draft',
  'keep_final',
  'keep',
  'discard',
  'discard_final',
  'discard_hand',
  'discard_display',
  'reputation',
  'partner',
  'partner_zoo',
  'university',
  'hire_worker',
  'support',
  'release',
  'play_project',
  'play_release',
  'support_display',
  'release_display',
  'play_project_display',
  'play_release_display',
  'donate',
  'take_card_instead',
  'determination',
  'done',
  'finish',
  'skip',
  'yes',
  'no',
  'resolve',
  'hunt',
  'play',
  'aquarium_play',
  'play_display',
  'aquarium_play_display',
  'take_small',
  'break',
  'sponsors_money',
  'sponsor_money_mode',
  'sponsor_play_mode',
  'sponsor_discard_money',
  'sponsor_discard_coupon',
  'sponsor_discard_play',
  'sponsor_discard_snap',
  'build',
  'build_extra',
  'engineer',
  'place',
  'sponsor_building',
  'sawing',
  'expand_enclosure',
  'copy_uncovered_bonus',
  'lift',
  'relocate_selected',
  'cancel_relocation',
  'relocate_building',
  'move',
  'migrate_aquarium',
  'deck',
  'deck_remaining',
  'display',
  'snap',
  'snap_two',
  'replenish',
  'take',
  'pick',
  'upgrade',
  'worker',
  'money',
  'appeal',
  'pay',
  'clever',
  'multiplier',
  'boost',
  'boost_high',
  'boost_low',
  'x_for_money',
  'money_for_x',
  'x_for_reputation',
  'money_for_reputation',
  'sell',
  'tuck',
  'store_card',
  'rescue',
  'glide',
  'pouch',
  'adapt',
  'shark_attack',
  'mark',
  'return_worker',
  'claim_continent',
  'copy',
  'discard_person',
  'dive',
  'reveal',
  'search',
  'kind',
  'target',
  'kiosk',
  'card',
  'tile',
  'reef',
  'project',
  'cube',
  'token',
]);

const KNOWN_TILE_PY_IDS = new Set([
  'money10',
  'xtoken3',
  'reputation2',
  'university',
  'partner_zoo',
  'enclosure3',
  'cards3',
  'multiplier',
  'sponsor',
  'ignore_animal_requirements_3',
  'base_project_requirement_icon_1',
  'extra_shift_1',
  'posturing_3',
  'adaptation_3',
  'snap_and_hand_limit_1',
]);

const BUILDING_KIND_ALIASES: Record<string, string> = {
  large_bird_aviary: 'aviary',
  bird_aviary: 'aviary',
  aviary: 'aviary',
  reptile: 'reptile_house',
  reptile_house: 'reptile_house',
  petting: 'petting_zoo',
  petting_zoo: 'petting_zoo',
  small_aquarium: 'small_aquarium',
  large_aquarium: 'large_aquarium',
  tunnel: 'sponsor:279',
  'sponsor:279': 'sponsor:279',
  standard_enclosure: 'enclosure',
};

export function normalizeBuildingKind(raw: unknown): string {
  const s = String(raw || '').trim().toLowerCase();
  if (!s) return '';
  if (s.startsWith('standard_') || s.startsWith('enclosure:')) return 'enclosure';
  return BUILDING_KIND_ALIASES[s] ?? s;
}

/**
 * Determines whether the currently seated player (`room.you`) has already submitted at least one
 * historical action in this match (`RT-78` exam anti-cheat fix).
 * Avoids falsely penalizing honest players whose first frame has `seq >= 1` because Seat 0 is a Bot
 * or other seats submitted earlier in a simultaneous `actionDraft` / `setup` phase.
 */
export function hasOwnSubmittedAction(room: Envelope | null | undefined): boolean {
  if (!room || !room.started || room.you < 0) return false;
  const seat = room.you;
  const st = room.state;

  if (room.lastExecutedAction && room.lastExecutedAction.player === seat) {
    return true;
  }
  if (
    Array.isArray(room.recentExecutedActions) &&
    room.recentExecutedActions.some((item) => item && item.player === seat)
  ) {
    return true;
  }
  if (room.seq <= 0) return false;
  if (!st) return room.seq > 0;
  if (st.phase === 'ended') return true;

  const me = st.players?.[seat];
  if (me && (me.turnsTaken || 0) > 0) return true;
  if (me && ((me.played?.length || 0) > 0 || (me.enclosures?.length || 0) > 0)) return true;

  if (st.phase === 'actionDraft' && st.actionDraft) {
    const ad = st.actionDraft;
    if ((ad.round || 1) > 1) return true;
    if ((ad.kept?.length || 0) > 0) return true;
    if (ad.submitted?.[seat]) return true;
    return false;
  }

  if (st.phase === 'setup') {
    const hasDraftPhase =
      (st.ruleset === 'marine' || room.options?.ruleset === 'marine') &&
      (st.options?.actionCards ?? room.options?.actionCards) === 'draft';
    if (hasDraftPhase) return true;
    const stillWaitingMyKeep =
      Array.isArray(st.pending) && st.pending.some((q) => q.player === seat && q.kind === 'keep');
    return !stillWaitingMyKeep;
  }

  // Reaching `playing` with `seq > 0` means all players already completed initial `setup_keep`.
  return true;
}

function normalizeUniversity(raw: unknown): string {
  const s = String(raw || '').trim();
  return GO_TO_PY_UNIVERSITY[s] ?? s;
}

function normalizeTile(raw: unknown): string {
  const s = String(raw || '').trim();
  return GO_TO_PY_TILE[s] ?? s;
}

function normalizeAssocTask(raw: unknown): string {
  const s = String(raw || '').trim();
  if (s === 'partner' || s === 'partner_zoo') return 'partner_zoo';
  return s;
}

function stripExtraWorkers(key: unknown[]): { base: unknown[]; extraWorkers: number } {
  const base = [...key];
  let extraWorkers = 0;
  if (base.length >= 2 && base[base.length - 2] === 'extra_workers') {
    const n = Number(base[base.length - 1]);
    if (Number.isFinite(n)) extraWorkers = n;
    base.splice(base.length - 2, 2);
  }
  return { base, extraWorkers };
}

function canonicalCells(raw: unknown): string | null {
  if (!Array.isArray(raw)) return null;
  const pairs: string[] = [];
  for (const item of raw) {
    if (Array.isArray(item) && item.length >= 2) {
      const q = Number(item[0]);
      const r = Number(item[1]);
      if (!Number.isFinite(q) || !Number.isFinite(r)) return null;
      pairs.push(`${q},${r}`);
    } else if (item && typeof item === 'object') {
      const h = item as Record<string, unknown>;
      const q = Number(h.q);
      const r = Number(h.r);
      if (!Number.isFinite(q) || !Number.isFinite(r)) return null;
      pairs.push(`${q},${r}`);
    } else {
      return null;
    }
  }
  pairs.sort();
  return pairs.join('|');
}

function canonicalGoAllocation(alloc: unknown): string | null {
  if (!alloc || typeof alloc !== 'object' || Array.isArray(alloc)) return null;
  const pairs: string[] = [];
  for (const [k, v] of Object.entries(alloc as Record<string, unknown>)) {
    const goId = Number(k);
    const n = Number(v);
    if (!Number.isFinite(goId) || !Number.isFinite(n)) return null;
    if (n <= 0) continue;
    pairs.push(`${goId - 1}:${n}`);
  }
  pairs.sort();
  return pairs.join('|');
}

function canonicalPyAllocation(raw: unknown): string | null {
  if (!Array.isArray(raw)) return null;
  const pairs: string[] = [];
  for (const item of raw) {
    if (!Array.isArray(item) || item.length < 2) return null;
    const pyBid = Number(item[0]);
    const n = Number(item[1]);
    if (!Number.isFinite(pyBid) || !Number.isFinite(n)) return null;
    if (n <= 0) continue;
    pairs.push(`${pyBid}:${n}`);
  }
  pairs.sort();
  return pairs.join('|');
}

function resolveCardFromSlotOrId(raw: unknown, state?: State | null): string | null {
  if (typeof raw === 'number' && Number.isInteger(raw)) {
    return state?.display?.[raw] ?? null;
  }
  if (typeof raw === 'string') {
    if (/^\d{3}$/.test(raw)) return raw;
    if (/^\d$/.test(raw) && state?.display?.[Number(raw)]) {
      return state.display[Number(raw)];
    }
    return raw;
  }
  return null;
}

function sortedStrings(list: unknown): string[] {
  if (!Array.isArray(list)) return [];
  return list.map(String).sort();
}

function arraysEqual(a: string[], b: string[]): boolean {
  return a.length === b.length && a.every((v, i) => v === b[i]);
}

function parsePyActExtras(base: unknown[]): { boost: number; discardBoost: string } {
  let boost = 0;
  let discardBoost = '';
  if (base.length >= 3 && typeof base[2] === 'number' && Number.isFinite(base[2])) {
    boost = base[2];
  }
  if (base.length >= 4) {
    if (base[3] === 'discard' && base.length >= 5) {
      discardBoost = String(base[4] || '');
    } else if (typeof base[3] === 'string' && /^\d{3}$/.test(base[3])) {
      discardBoost = base[3];
    }
  }
  return { boost, discardBoost };
}

/**
 * Auto-fetch gate for `/hint`:
 * - Always allowed on `engine === 'go'` or `botCompute === 'cpu'`.
 * - On `18796` (`isArkos20Backend(meta)`), RX 9070 GPU is free, so auto-fetch is also allowed
 *   when `botCompute === 'gpu'` (or omitted, matching `18796`'s GPU HIP Graph default).
 * - On legacy non-Arkos-2.0 Python rooms, still blocks omitted/`'gpu'` to avoid unintended GPU load.
 */
export function canAutoFetchCoachHint(
  room: Pick<Envelope, 'engine' | 'botCompute'> | null | undefined,
  meta?: RuntimeHealthMetadata | null,
): boolean {
  if (!room) return false;
  if (room.engine === 'go' || room.botCompute === 'cpu') return true;
  if (isGpuLocked(meta)) return true; // Will safely force compute=cpu in buildHintUrl
  if (isArkos20Backend(meta)) return true;
  return false;
}

function parseFirstNumber(text: string, pattern: RegExp): number | null {
  const m = text.match(pattern);
  if (!m) return null;
  const n = Number(m[1]);
  return Number.isFinite(n) ? n : null;
}

/**
 * Parses Python PPO metadata emitted in `rec.reasons`:
 * - `PPO 策略概率：XX.X%`
 * - `胜率评估：XX.X%`
 * - `预计第 X.XX 名`
 * - `价值估值 ±X.XX`
 */
export function parseRecommendationMeta(rec: Pick<HintRecommendation, 'reasons' | 'score'> | null | undefined): RecommendationMeta {
  if (!rec) {
    return { policyProbPct: null, winPct: null, expRank: null, valueEstimate: null };
  }
  const joined = (rec.reasons || []).join(' ');
  const policyProbPct = parseFirstNumber(joined, /PPO\s*策略概率\s*[:：]\s*([0-9]+(?:\.[0-9]+)?)\s*%/i);
  const winPct = parseFirstNumber(joined, /(?:胜率|夺冠率)评估\s*[:：]\s*([0-9]+(?:\.[0-9]+)?)\s*%/);
  const expRank = parseFirstNumber(joined, /预计第\s*([0-9]+(?:\.[0-9]+)?)\s*名/);
  const valueEstimate = parseFirstNumber(joined, /价值估值\s*([+-]?[0-9]+(?:\.[0-9]+)?)/);
  return { policyProbPct, winPct, expRank, valueEstimate };
}

function safeParseJsonArray(raw: unknown): unknown[] | null {
  if (typeof raw !== 'string') return null;
  const trimmed = raw.trim();
  if (!trimmed.startsWith('[')) return null;
  try {
    const parsed: unknown = JSON.parse(trimmed);
    return Array.isArray(parsed) ? parsed : null;
  } catch {
    return null;
  }
}

function isActionKind(v: unknown): v is RootActionKind {
  return typeof v === 'string' && (ACTION_KINDS as readonly string[]).includes(v);
}

function extractCardIdsFromText(text: string, resolveCard?: (id: string) => ReferenceCard | undefined): string[] {
  const found: string[] = [];
  const seen = new Set<string>();
  for (const m of text.matchAll(/\b(\d{3})\b/g)) {
    const id = m[1];
    if (seen.has(id)) continue;
    if (!resolveCard || resolveCard(id)) {
      seen.add(id);
      found.push(id);
    }
  }
  return found;
}

function collectKeyCards(
  value: unknown,
  out: Set<string>,
  state?: State | null,
  resolveCard?: (id: string) => ReferenceCard | undefined,
): void {
  if (typeof value === 'string') {
    if (/^\d{3}$/.test(value) && (!resolveCard || resolveCard(value))) {
      out.add(value);
    }
    return;
  }
  if (Array.isArray(value)) {
    for (const item of value) collectKeyCards(item, out, state, resolveCard);
  }
}

function detectActionFromLabel(text: string): RootActionKind | null {
  if (/动物行动|动物卡|执行动物|用动物/.test(text)) return 'animals';
  if (/建造行动|建造卡|执行建造|用建造/.test(text)) return 'build';
  if (/卡牌行动|卡牌卡|执行卡牌|用卡牌/.test(text)) return 'cards';
  if (/协会行动|协会卡|执行协会|用协会/.test(text)) return 'association';
  if (/赞助商行动|赞助商卡|执行赞助商|用赞助商/.test(text)) return 'sponsors';
  return null;
}

function classifyLabelMode(text: string): 'x' | 'money' | 'snap' | 'normal' {
  if (/拿取\s*1\s*枚?\s*X|取\s*1\s*X|改取\s*X|xtoken/i.test(text)) return 'x';
  if (/精选|snap|捕捉/i.test(text)) return 'snap';
  if (/拿钱|领钱|赞助商收入|收入\s*\+|推进休息|休息\s*\+|money/i.test(text)) return 'money';
  return 'normal';
}

/**
 * Extracts Top-1 action card slot & card IDs from either Go hints or Python `pyopt:` hints.
 */
export function extractCoachTop1(
  hint: TrainingHint | null | undefined,
  state?: State | null,
  resolveCard?: (id: string) => ReferenceCard | undefined,
): CoachTop1Target | null {
  const top = hint?.recommendations?.[0];
  if (!top) return null;

  const cmd = (top.command || {}) as Record<string, unknown>;
  let actionKind: RootActionKind | null = null;
  const cardSet = new Set<string>();

  if (isActionKind(cmd.action)) {
    actionKind = cmd.action;
  }

  if (Array.isArray(cmd.cards)) {
    for (const c of cmd.cards) {
      if (typeof c === 'string' && (!resolveCard || resolveCard(c))) {
        cardSet.add(c);
      }
    }
  }

  if (Array.isArray(cmd.slots) && state?.display) {
    for (const slot of cmd.slots) {
      const idx = Number(slot);
      if (Number.isInteger(idx) && state.display[idx]) {
        cardSet.add(state.display[idx]);
      }
    }
  }

  const pyKey = safeParseJsonArray(cmd.target);
  if (pyKey && pyKey.length > 0) {
    const tag = String(pyKey[0] || '');
    if ((tag === 'act' || tag === 'xtoken') && isActionKind(pyKey[1])) {
      actionKind = pyKey[1];
    } else if (tag === 'break' || tag === 'sponsors_money') {
      actionKind = 'sponsors';
    } else if (
      (tag === 'snap' || tag === 'play_display' || tag === 'aquarium_play_display' || tag === 'take_small' || tag === 'display') &&
      state?.display
    ) {
      const slotIdx = Number(pyKey[1]);
      if (Number.isInteger(slotIdx) && state.display[slotIdx]) {
        cardSet.add(state.display[slotIdx]);
      }
    }
    collectKeyCards(pyKey.slice(1), cardSet, state, resolveCard);
  } else if (typeof cmd.target === 'string') {
    if (isActionKind(cmd.target)) {
      actionKind = cmd.target;
    } else {
      for (const id of extractCardIdsFromText(cmd.target, resolveCard)) {
        cardSet.add(id);
      }
    }
  }

  for (const id of extractCardIdsFromText(top.label || '', resolveCard)) {
    cardSet.add(id);
  }

  if (!actionKind) {
    actionKind = detectActionFromLabel(top.label || '');
  }

  return {
    actionKind,
    cardIds: [...cardSet],
    label: top.label || '推荐操作',
  };
}

function formatPickedCards(
  cards: unknown[],
  resolveCard?: (id: string) => ReferenceCard | undefined,
): string {
  const clean = cards.map((c) => String(c)).filter(Boolean);
  if (clean.length === 0) return '';
  const shown = clean.slice(0, 8).map((id) => {
    const card = resolveCard?.(id);
    return card?.name ? `「${card.name}」` : `#${id}`;
  });
  return clean.length > 8 ? `${shown.join('、')} 等 ${clean.length} 张` : shown.join('、');
}

export function summarizePlayerCommand(
  command: Record<string, unknown>,
  state?: State | null,
  resolveCard?: (id: string) => ReferenceCard | undefined,
): string {
  const kind = String(command.kind || '');
  if (kind === 'action') {
    const act = String(command.action || '');
    const actName = label(act);
    const mode = String(command.mode || '');
    if (mode === 'x') return `取 1 枚 X（${actName}）`;
    if (mode === 'money') return '赞助商拿钱 + 推进休息';
    if (mode === 'snap') {
      const slotList = Array.isArray(command.slots)
        ? command.slots.map((i) => Number(i) + 1).join('/')
        : '';
      return slotList ? `卡牌精选（第 ${slotList} 槽）` : '卡牌精选';
    }
    const extras: string[] = [];
    const boost = Number(command.boost || 0);
    if (boost > 0) extras.push(`+${boost}X`);
    if (command.discardBoost) extras.push(`弃#${String(command.discardBoost)}`);
    return `执行${actName}行动${extras.length ? `（${extras.join('、')}）` : ''}`;
  }
  if (kind === 'actionDraft') {
    const picks = Array.isArray(command.cards) ? command.cards.map(String) : [];
    return picks.length ? `轮抽选择 ${picks.map((id) => label(id)).join('、')}` : '轮抽行动卡';
  }
  if (kind === 'harbor') {
    const cid = Array.isArray(command.cards) && command.cards[0] ? `#${command.cards[0]}` : '';
    return `商业港口弃 ${cid} 得 3 钱`;
  }
  if (kind === 'returnStored') {
    const cid = Array.isArray(command.cards) && command.cards[0] ? `#${command.cards[0]}` : '';
    return `洞穴取回 ${cid}`;
  }
  if (kind === 'useBonus') {
    return `使用灰片 ${label(String(command.choice || ''))}`;
  }
  if (kind === 'choice') {
    const choice = typeof command.choice === 'string' ? command.choice : '';
    if (choice === 'finish') return '结束当前行动';
    if (choice === 'skip') return '跳过当前效果';
    if (choice === 'donate') return '捐赠 +1 保护点';
    if (choice === 'deck') return '从牌库抽牌';
    if (choice === 'deckRemaining') return '从牌库摸满剩余牌';
    if (choice === 'determination') return '改用果断';
    if (choice === 'takeCard') return '免费取牌代替捐赠';
    if (Array.isArray(command.tasks) && command.tasks.length > 0) {
      const t = command.tasks[0] as Record<string, unknown>;
      const tKind = String(t?.kind || '');
      const tTarget = t?.target ? label(String(t.target)) : '';
      return `协会任务：${label(tKind)}${tTarget ? ` · ${tTarget}` : ''}`;
    }
    if (Array.isArray(command.buildings) && command.buildings.length > 0) {
      const b = command.buildings[0] as Record<string, unknown>;
      return `建造${label(String(b?.kind || 'enclosure'))}`;
    }
    if (Array.isArray(command.cards) && command.cards.length > 0) {
      const myPendingKind = state?.pending?.find((q) => q.player === state.you)?.kind || '';
      const prefix =
        state?.phase === 'setup'
          ? '保留起手牌：'
          : myPendingKind === 'keep'
            ? '保留卡牌：'
            : myPendingKind === 'discard'
              ? '弃置卡牌：'
              : myPendingKind === 'objective'
                ? '弃置终局计分卡：'
                : '选择卡牌 ';
      return `${prefix}${formatPickedCards(command.cards, resolveCard)}`;
    }
    if (Array.isArray(command.slots) && command.slots.length > 0) {
      const idx = Number(command.slots[0]);
      const cid = state?.display?.[idx];
      return cid ? `选展示区第 ${idx + 1} 槽 #${cid}` : `选展示区第 ${idx + 1} 槽`;
    }
    if (choice && !choice.startsWith('pyopt:')) {
      return `选择 ${label(choice)}`;
    }
    if (typeof command.target === 'string' && command.target) {
      return `选择 ${label(command.target)}`;
    }
  }
  return label(kind) || '当前操作';
}

function getPlayerHousingCompare(
  playerCmd: Record<string, unknown>,
  pyHousing: unknown,
  state?: State | null,
  seat?: number,
): boolean | null {
  if (playerCmd.mode === 'flock') {
    if (pyHousing === 'flock') return true;
    if (typeof pyHousing === 'number' && Number.isFinite(pyHousing)) {
      const encs = seat !== undefined && seat >= 0 ? state?.players?.[seat]?.enclosures : undefined;
      if (!encs?.length) return null;
      const targetEnc = encs.find((e) => e.id - 1 === pyHousing);
      if (!targetEnc) return false;
      return !!targetEnc.animal;
    }
    return false;
  }
  if (Array.isArray(playerCmd.enclosures) && playerCmd.enclosures.length > 0) {
    const goId = Number(playerCmd.enclosures[0]);
    if (!Number.isFinite(goId)) return null;
    if (typeof pyHousing === 'number' && Number.isFinite(pyHousing)) {
      return goId - 1 === pyHousing;
    }
    if (Array.isArray(pyHousing)) {
      const pyAlloc = canonicalPyAllocation(pyHousing);
      if (pyAlloc === null) return null;
      const single = pyAlloc.split('|');
      return single.length === 1 && single[0].startsWith(`${goId - 1}:`);
    }
    return null;
  }
  if (playerCmd.allocation && typeof playerCmd.allocation === 'object') {
    const goAlloc = canonicalGoAllocation(playerCmd.allocation);
    if (goAlloc === null) return null;
    if (Array.isArray(pyHousing)) {
      const pyAlloc = canonicalPyAllocation(pyHousing);
      return pyAlloc === null ? null : goAlloc === pyAlloc;
    }
    if (typeof pyHousing === 'number' && Number.isFinite(pyHousing)) {
      // Non-aquarium special enclosures (petting_zoo, reptile_house, aviary) send `{ allocation: { goId: cap } }`
      // while Python encodes `opt.key[2]` as single integer `bid = goId - 1`.
      const keys = Object.keys(playerCmd.allocation as Record<string, unknown>)
        .map((k) => Number(k))
        .filter((n) => Number.isFinite(n));
      return keys.length === 1 && keys[0] - 1 === pyHousing;
    }
    return null;
  }
  return null;
}

function compareAnimalMods(playerCmd: Record<string, unknown>, pyMods: unknown[]): boolean | null {
  const playerExtra = !!playerCmd.animalExtraPayment;
  const playerTile = playerCmd.useBonus === 'ignore_animal_requirements_3';
  const playerWaiver = !!playerCmd.animalWaiver;
  const playerWaiverReq = playerWaiver ? String(playerCmd.animalWaiverRequirement || '') : '';
  const playerCamo = typeof playerCmd.camouflage === 'string' ? playerCmd.camouflage : '';
  const playerCamoReq = playerCamo ? String(playerCmd.ignoreRequirement || '') : '';

  let pyExtra = false;
  let pyTile = false;
  let pyWaiver = false;
  let pyWaiverReq = '';
  let pyCamo = '';
  let pyCamoReq = '';

  for (let i = 0; i < pyMods.length; i += 1) {
    const m = pyMods[i];
    if (m === 'extra_payment') {
      pyExtra = true;
    } else if (m === 'ignore_animal_requirements_3') {
      pyTile = true;
    } else if (m === 'sponsor_discount') {
      continue;
    } else if (m === 'variant_waiver') {
      // Flat pair format in py_room_worker.py: ('variant_waiver', waiver_req)
      pyWaiver = true;
      if (i + 1 < pyMods.length && typeof pyMods[i + 1] === 'string') {
        pyWaiverReq = String(pyMods[i + 1]);
        i += 1;
      }
    } else if (typeof m === 'string' && /^\d{3}$/.test(m)) {
      // Flat pair format in py_room_worker.py: (camo_src_card_id, camo_req)
      pyCamo = m;
      if (i + 1 < pyMods.length && typeof pyMods[i + 1] === 'string') {
        pyCamoReq = String(pyMods[i + 1]);
        i += 1;
      }
    } else if (Array.isArray(m) && m.length >= 1) {
      if (m[0] === 'variant_waiver') {
        pyWaiver = true;
        if (typeof m[1] === 'string') pyWaiverReq = m[1];
      } else if (typeof m[0] === 'string' && /^\d{3}$/.test(m[0])) {
        pyCamo = m[0];
        if (typeof m[1] === 'string') pyCamoReq = m[1];
      } else {
        return null;
      }
    } else {
      return null;
    }
  }

  if (playerExtra !== pyExtra) return false;
  if (playerTile !== pyTile) return false;
  if (playerWaiver !== pyWaiver) return false;
  if (playerWaiver && playerWaiverReq && pyWaiverReq && playerWaiverReq !== pyWaiverReq) return false;
  if (playerCamo !== pyCamo) return false;
  if (playerCamo && playerCamoReq && pyCamoReq && playerCamoReq !== pyCamoReq) return false;
  return true;
}

/**
 * Semantically matches a structured Go `GameCommand` against a Python `py_room_worker.py` `opt.key` tuple.
 * Returns:
 * - `true`: definitely the exact same move
 * - `false`: definitely a different move within a known comparable schema
 * - `null`: unknown/ambiguous schema (caller MUST NOT emit a false mismatch!)
 */
function matchCommandToPyKey(
  command: Record<string, unknown>,
  rawPyKey: unknown[],
  preLive: Envelope,
  recLabel: string,
): boolean | null {
  if (rawPyKey.length === 0) return null;
  const { base, extraWorkers } = stripExtraWorkers(rawPyKey);
  if (base.length === 0) return null;
  const tag = String(base[0] || '');
  const state = preLive.state as ExerciseState | undefined;
  const kind = String(command.kind || '');
  const choice = typeof command.choice === 'string' ? command.choice : '';
  const target = typeof command.target === 'string' ? command.target : '';
  const inputKind = state?.resolution?.input?.kind || '';
  const pendingKind = state?.pending?.find((q) => q.player === preLive.you)?.kind || '';

  // Recognize tile bonus shortcuts where `key[0]` is a known pyTileId directly (`conservation_tile`).
  if (!RECOGNIZED_PY_VERBS.has(tag) && !KNOWN_TILE_PY_IDS.has(tag)) {
    return null;
  }

  // 1. Root turn actions: `act`, `xtoken`, `break` / `sponsors_money`, root `snap`.
  if (kind === 'action') {
    const action = String(command.action || '');
    const mode = String(command.mode || '');
    if (mode === 'x') {
      if (tag === 'xtoken') return String(base[1] || '') === action;
      if (tag === 'act' || tag === 'break' || tag === 'sponsors_money' || tag === 'snap' || tag === 'snap_two') {
        return false;
      }
      return null;
    }
    if (mode === 'money') {
      if (tag === 'break' || tag === 'sponsors_money' || tag === 'sponsor_money_mode') return action === 'sponsors';
      if (tag === 'act') {
        if (String(base[1] || '') !== 'sponsors') return false;
        const pyExtras = parsePyActExtras(base);
        const goBoost = Number(command.boost || 0);
        const goDiscard = String(command.discardBoost || '');
        return goBoost === pyExtras.boost && goDiscard === pyExtras.discardBoost;
      }
      if (tag === 'xtoken' || tag === 'snap' || tag === 'snap_two' || tag === 'sponsor_play_mode') return false;
      return null;
    }
    if (mode === 'snap') {
      if (tag === 'snap') {
        const slots = Array.isArray(command.slots) ? command.slots.map(Number) : [];
        return slots.length === 1 && slots[0] === Number(base[1]);
      }
      if (tag === 'snap_two') {
        const slots = Array.isArray(command.slots) ? command.slots.map(Number).sort((a, b) => a - b) : [];
        const pySlots = [Number(base[1]), Number(base[2])].sort((a, b) => a - b);
        return slots.length === 2 && slots[0] === pySlots[0] && slots[1] === pySlots[1];
      }
      if (tag === 'act') {
        if (String(base[1] || '') !== 'cards') return false;
        const pyExtras = parsePyActExtras(base);
        const goBoost = Number(command.boost || 0);
        const goDiscard = String(command.discardBoost || '');
        return goBoost === pyExtras.boost && goDiscard === pyExtras.discardBoost;
      }
      if (tag === 'xtoken' || tag === 'break' || tag === 'sponsors_money') return false;
      return null;
    }
    // Regular root action (`mode === ''`)
    if (tag === 'act') {
      if (String(base[1] || '') !== action) return false;
      if (classifyLabelMode(recLabel) !== 'normal') return false;
      const pyExtras = parsePyActExtras(base);
      const goBoost = Number(command.boost || 0);
      const goDiscard = String(command.discardBoost || '');
      return goBoost === pyExtras.boost && goDiscard === pyExtras.discardBoost;
    }
    if (tag === 'xtoken' || tag === 'break' || tag === 'sponsors_money' || tag === 'snap' || tag === 'snap_two') {
      return false;
    }
    return null;
  }

  // 2. Universal interrupts: harbor, returnStored, useBonus, actionDraft.
  if (kind === 'harbor') {
    if (tag === 'harbor') {
      const cid = Array.isArray(command.cards) ? String(command.cards[0] || '') : '';
      return cid === String(base[1] || '');
    }
    return RECOGNIZED_PY_VERBS.has(tag) ? false : null;
  }
  if (kind === 'returnStored') {
    if (tag === 'return_stored') {
      const cid = Array.isArray(command.cards) ? String(command.cards[0] || '') : '';
      return cid === String(base[1] || '');
    }
    return RECOGNIZED_PY_VERBS.has(tag) ? false : null;
  }
  if (kind === 'useBonus') {
    if (tag === 'use_track_tile') {
      return normalizeTile(choice) === normalizeTile(base[1]);
    }
    return RECOGNIZED_PY_VERBS.has(tag) ? false : null;
  }
  if (kind === 'actionDraft') {
    if (tag === 'draft' || tag === 'keep_final') {
      return arraysEqual(sortedStrings(command.cards), sortedStrings(base.slice(1)));
    }
    return null;
  }

  if (kind !== 'choice') {
    return null;
  }

  // 3. Association tasks array (`tasks: [{ kind, target?, tier?, animal?, extraWorkers? }]`).
  if (Array.isArray(command.tasks) && command.tasks.length > 0) {
    const t = command.tasks[0] as Record<string, unknown>;
    const tKind = normalizeAssocTask(t?.kind);
    const tTarget = String(t?.target || '');
    const tExtra = Number(t?.extraWorkers || 0);

    if (tag === 'done' || tag === 'skip' || tag === 'donate' || tag === 'take_card_instead' || tag === 'determination') {
      return false;
    }
    if (tKind === 'reputation') {
      if (tag === 'reputation') return tExtra === extraWorkers;
      if (tag === 'partner_zoo' || tag === 'partner' || tag === 'university' || tag === 'hire_worker' || tag.startsWith('support') || tag.startsWith('release') || tag.startsWith('play_project') || tag.startsWith('play_release')) {
        return false;
      }
      return null;
    }
    if (tKind === 'partner_zoo') {
      if (tag === 'partner_zoo' || tag === 'partner') {
        return tTarget === String(base[1] || '') && tExtra === extraWorkers;
      }
      if (tag === 'reputation' || tag === 'university' || tag === 'hire_worker' || tag.startsWith('support') || tag.startsWith('release') || tag.startsWith('play_project') || tag.startsWith('play_release')) {
        return false;
      }
      return null;
    }
    if (tKind === 'university') {
      if (tag === 'university') {
        return normalizeUniversity(tTarget) === normalizeUniversity(base[1]) && tExtra === extraWorkers;
      }
      if (tag === 'reputation' || tag === 'partner_zoo' || tag === 'partner' || tag === 'hire_worker' || tag.startsWith('support') || tag.startsWith('release') || tag.startsWith('play_project') || tag.startsWith('play_release')) {
        return false;
      }
      return null;
    }
    if (tKind === 'hire') {
      if (tag === 'hire_worker') return tExtra === extraWorkers;
      if (tag === 'reputation' || tag === 'partner_zoo' || tag === 'partner' || tag === 'university' || tag.startsWith('support') || tag.startsWith('release') || tag.startsWith('play_project') || tag.startsWith('play_release')) {
        return false;
      }
      return null;
    }
    if (tKind === 'project') {
      const isProjectVerb =
        tag === 'support' ||
        tag === 'release' ||
        tag === 'play_project' ||
        tag === 'play_release' ||
        tag === 'support_display' ||
        tag === 'release_display' ||
        tag === 'play_project_display' ||
        tag === 'play_release_display';
      if (!isProjectVerb) {
        if (tag === 'reputation' || tag === 'partner_zoo' || tag === 'partner' || tag === 'university' || tag === 'hire_worker') {
          return false;
        }
        return null;
      }
      if (tExtra !== extraWorkers) return false;
      const pyProjId = tag.endsWith('_display')
        ? resolveCardFromSlotOrId(base[1], state)
        : String(base[1] || '');
      if (!pyProjId) return null;
      if (pyProjId !== tTarget) return false;
      if (t.tier !== undefined && base.length >= 3 && typeof base[2] === 'number' && Number.isFinite(base[2])) {
        if (Number(t.tier) + 1 !== base[2]) return false;
      }
      const goAnimal = String(t.animal || '');
      if (goAnimal) {
        const pyAnimal = base.length >= 5 && typeof base[4] === 'string' ? base[4] : '';
        if (pyAnimal && pyAnimal !== goAnimal) return false;
        if (!pyAnimal && tag.includes('release')) return null;
      }
      return true;
    }
    return null;
  }

  // 4. Buildings (`buildNext`, `extraBuilding`, `freeBuilding`, `engineerCopy`).
  if (Array.isArray(command.buildings) && command.buildings.length > 0) {
    const b = command.buildings[0] as Record<string, unknown>;
    const bKind = normalizeBuildingKind(b?.kind);
    const goCells = canonicalCells(b?.cells);
    if (goCells === null) return null;

    if (tag === 'done' || tag === 'skip') return false;
    if (tag === 'build' || tag === 'build_extra' || tag === 'engineer' || tag === 'place') {
      const isExtraCmd = choice === 'extraBuilding';
      if (isExtraCmd !== (tag === 'build_extra')) return false;
      const pyKind = normalizeBuildingKind(base[1]);
      if (bKind && pyKind && pyKind !== bKind) return false;
      // Handle `[tag, kind, size, cells]` and `[tag, kind, cells]`.
      const pyCellsRaw = base.length >= 4 && Array.isArray(base[3]) ? base[3] : Array.isArray(base[2]) ? base[2] : null;
      if (!pyCellsRaw) return null;
      const pyCells = canonicalCells(pyCellsRaw);
      if (pyCells === null) return null;
      return goCells === pyCells;
    }
    return null;
  }

  // 5. Reconstruction relocations (`relocations: [{ building, cells }]`).
  if (Array.isArray(command.relocations) && command.relocations.length > 0) {
    if (tag === 'skip' || tag === 'done') return false;
    if (tag === 'relocate_building') {
      const r0 = command.relocations[0] as Record<string, unknown>;
      const goBid = Number(r0?.building);
      const goCells = canonicalCells(r0?.cells);
      const pyCells = canonicalCells(base[2]);
      if (!Number.isFinite(goBid) || goCells === null || pyCells === null) return null;
      return goBid - 1 === Number(base[1]) && goCells === pyCells;
    }
    return null;
  }

  // 5b. Repeat action prompt (`repeatAction` -> `GameTable` sends `{ kind: 'choice', choice: 'finish' }` or
  // `{ kind: 'choice', boost, discardBoost, mode, slots? }`; Python emits `('skip',)` / `('repeat',)` / `('act', repeatAction, boost, ...)`).
  if (inputKind === 'repeatAction' || pendingKind === 'repeatAction') {
    if (choice === 'finish' || choice === 'skip') {
      if (tag === 'skip' || tag === 'done' || tag === 'finish') return true;
      if (tag === 'repeat' || tag === 'repeat_action' || tag === 'act') return false;
      return null;
    }
    const repeatAct = String(state?.resolution?.repeatAction || '');
    if (tag === 'repeat' || tag === 'repeat_action') {
      if (base.length >= 2 && repeatAct) return String(base[1] || '') === repeatAct;
      return true;
    }
    if (tag === 'act') {
      if (repeatAct && String(base[1] || '') !== repeatAct) return false;
      const pyExtras = parsePyActExtras(base);
      const goBoost = Number(command.boost || 0);
      const goDiscard = String(command.discardBoost || '');
      return goBoost === pyExtras.boost && goDiscard === pyExtras.discardBoost;
    }
    if (tag === 'skip' || tag === 'done' || tag === 'finish') return false;
    return null;
  }

  // 5c. Extra action prompt (`extraAction` -> `GameTable` sends `{ kind: 'choice', action, mode?, boost?, discardBoost?, slots? }`, or `choice: 'skip'`).
  if (inputKind === 'extraAction' || pendingKind === 'extraAction') {
    if (choice === 'skip') {
      if (tag === 'skip') return true;
      if (tag === 'act' || tag === 'xtoken' || tag === 'extra_action') return false;
      return null;
    }
    const act = isActionKind(command.action)
      ? command.action
      : isActionKind(target)
        ? target
        : isActionKind(choice)
          ? choice
          : '';
    const cmdMode = typeof command.mode === 'string' ? command.mode : '';
    if (act) {
      if (cmdMode === 'x') {
        if (tag === 'xtoken') return String(base[1] || '') === act;
        if (tag === 'act' || tag === 'extra_action' || tag === 'skip') return false;
        return null;
      }
      if (tag === 'act' || tag === 'extra_action') {
        if (String(base[1] || '') !== act) return false;
        const pyExtras = parsePyActExtras(base);
        const goBoost = Number(command.boost || 0);
        const goDiscard = String(command.discardBoost || '');
        return goBoost === pyExtras.boost && goDiscard === pyExtras.discardBoost;
      }
      if (tag === 'xtoken' || tag === 'skip') return false;
      return null;
    }
  }

  // 5d. Cards mode prompt (`cardsMode` -> `GameTable` sends `{ kind: 'choice', mode: 'draw' }` or `{ kind: 'choice', mode: 'snap', slots: [...] }`).
  if (inputKind === 'cardsMode') {
    const cmdMode = typeof command.mode === 'string' ? command.mode : choice;
    if (cmdMode === 'draw') {
      if (tag === 'deck' || tag === 'draw') return true;
      if (tag === 'snap' || tag === 'snap_two' || tag === 'display' || tag === 'skip') return false;
      return null;
    }
    if (cmdMode === 'snap' && Array.isArray(command.slots) && command.slots.length > 0) {
      const goSlots = command.slots.map(Number).filter(Number.isFinite).sort((a, b) => a - b);
      if (tag === 'snap') {
        const pySlot = Number(base[1]);
        return Number.isFinite(pySlot) ? goSlots.length === 1 && goSlots[0] === pySlot : null;
      }
      if (tag === 'snap_two') {
        const pySlots = [Number(base[1]), Number(base[2])].sort((a, b) => a - b);
        return goSlots.length === 2 && goSlots[0] === pySlots[0] && goSlots[1] === pySlots[1];
      }
      if (tag === 'deck' || tag === 'draw' || tag === 'display' || tag === 'skip') return false;
      return null;
    }
  }

  // 6. Standard simple keyword choices (`finish`, `skip`, `donate`, `takeCard`, `determination`, `deck`, `deckRemaining`, `pay`, `reveal`, `dive`, `worker`, `money`, `appeal`, `refill`, etc.).
  if (choice === 'finish' || choice === 'done') {
    if (tag === 'done' || tag === 'finish') return true;
    return null;
  }
  if (choice === 'skip') {
    if (tag === 'skip') return true;
    return RECOGNIZED_PY_VERBS.has(tag) ? false : null;
  }
  if (choice === 'donate' || command.donate === true) {
    if (tag === 'donate') return true;
    if (tag === 'done' || tag === 'skip' || tag === 'take_card_instead') return false;
    return null;
  }
  if (choice === 'takeCard') {
    if (tag === 'take_card_instead') return true;
    if (tag === 'done' || tag === 'skip' || tag === 'donate') return false;
    return null;
  }
  if (choice === 'determination') {
    if (tag === 'determination') return true;
    return RECOGNIZED_PY_VERBS.has(tag) ? false : null;
  }
  if (choice === 'deck') {
    if (tag === 'deck') return true;
    if (tag === 'deck_remaining' || tag === 'display' || tag === 'snap' || tag === 'take' || tag === 'skip') return false;
    return null;
  }
  if (choice === 'deckRemaining') {
    if (tag === 'deck_remaining') return true;
    if (tag === 'deck' || tag === 'display' || tag === 'snap' || tag === 'skip') return false;
    return null;
  }
  if (choice === 'refill') {
    if (tag === 'replenish') return true;
    if (tag === 'skip') return false;
    return null;
  }
  if (choice === 'pay') {
    if (tag === 'pay') return true;
    if (tag === 'skip') return false;
    return null;
  }
  if (choice === 'reveal') {
    if (tag === 'reveal') return true;
    if (tag === 'skip') return false;
    return null;
  }
  if (choice === 'diving') {
    if (tag === 'dive') return true;
    if (tag === 'discard_person' || tag === 'skip') return false;
    return null;
  }
  if (choice === 'worker') {
    if (tag === 'worker') return true;
    if (tag === 'upgrade') return false;
    return null;
  }
  if (choice === 'upgrade' && target) {
    if (tag === 'upgrade') return String(base[1] || '') === target;
    if (tag === 'worker') return false;
    return null;
  }
  if (choice === 'search') {
    if (tag === 'search') return true;
    if (tag === 'skip') return false;
    return null;
  }
  if (choice === 'small' || choice === 'large') {
    if (tag === 'kind') return String(base[1] || '') === choice;
    return null;
  }
  if (choice === 'resolve' && pendingKind === 'hunter') {
    if (tag === 'resolve' || tag === 'hunt') return true;
    if (tag === 'skip') return false;
    return null;
  }

  // Trade / Sponsor exchange.
  if (choice && EXCHANGE_MAP[choice]) {
    if (tag === EXCHANGE_MAP[choice]) return true;
    if (tag === 'skip' || Object.values(EXCHANGE_MAP).includes(tag)) return false;
    return null;
  }

  // Boost action card to 1 or 5.
  if (inputKind.startsWith('boost_') && (choice === '1' || choice === '5')) {
    if (tag === 'boost') return String(base[1]) === choice;
    if (tag === 'boost_high') return choice === '5';
    if (tag === 'boost_low') return choice === '1';
    if (tag === 'skip') return false;
    return null;
  }

  // Sponsors mode prompt (`money` vs `play`).
  if (tag === 'sponsor_money_mode' || tag === 'sponsor_play_mode') {
    const mode = String(command.mode || choice || '');
    if (mode === 'money') return tag === 'sponsor_money_mode';
    if (mode === 'play' || mode === '') return tag === 'sponsor_play_mode';
    return null;
  }

  // Okapi stable / binary prompts (`yes` vs `no` / `skip`).
  if (tag === 'yes' || tag === 'no') {
    if (choice === 'skip' || choice === 'no') return tag === 'no';
    if (choice === 'yes' || (Array.isArray(command.cards) && command.cards.length > 0)) return tag === 'yes';
    return null;
  }

  // Reconstruction phase transitions (`relocate_selected`, `cancel_relocation`).
  if (tag === 'relocate_selected' || tag === 'cancel_relocation') {
    if (choice === 'cancel' || choice === 'skip') return tag === 'cancel_relocation';
    if (Array.isArray(command.relocations) && command.relocations.length > 0) return tag === 'relocate_selected';
    return null;
  }

  // Marine migration (`move`, `migrate_aquarium`).
  if (inputKind === 'migration' && Array.isArray(command.cards) && command.cards.length > 0) {
    if (tag === 'move' || tag === 'migrate_aquarium') {
      return String(command.cards[0]) === String(base[1] || '');
    }
    if (tag === 'done' || tag === 'skip') return false;
    return null;
  }

  // Marine reef / project reward / token / cube simultaneous ordering (supports numeric index OR string card/project IDs).
  if ((tag === 'reef' || tag === 'project' || tag === 'cube' || tag === 'token' || tag === 'unused_project') && (choice || target)) {
    const val = choice || target;
    if (/^\d+$/.test(val)) {
      const idxVal = base.length >= 2 && typeof base[base.length - 1] === 'number' ? Number(base[base.length - 1]) : null;
      if (idxVal !== null) return Number(val) === idxVal;
    }
    const strArgs = base.slice(1).map((x) => String(x));
    if (strArgs.includes(val)) return true;
    if (tag === 'cube' || tag === 'project' || tag === 'unused_project') return false;
    return null;
  }

  // Animal reputation gain (`animalReputation` -> `["gain"]` / `["reputation"]`).
  if (inputKind === 'animalReputation') {
    if (choice === 'gain' || choice === 'reputation') {
      if (tag === 'gain' || tag === 'reputation') return true;
      if (tag === 'skip') return false;
      return null;
    }
  }

  // Marine glide reward / pilfer payment.
  if (inputKind === 'glideReward' && (choice === 'reputation' || choice === 'appeal' || choice === 'kiosk')) {
    if (tag === choice) return true;
    if (tag === 'reputation' || tag === 'appeal' || tag === 'kiosk') return false;
    return null;
  }
  if (inputKind === 'pilferPayment' && (choice === 'money' || choice === 'card')) {
    if (tag === choice) return true;
    if (tag === 'money' || tag === 'card') return false;
    return null;
  }

  // Conservation / reputation bonus tiles (`["tile", pyTileId]` or direct tile id) and fallback `money` / `appeal`.
  if (pendingKind === 'conservationBonus' || pendingKind === 'reputationBonus') {
    if (tag === 'tile' && base.length >= 2) {
      return normalizeTile(choice) === normalizeTile(base[1]);
    }
    if (KNOWN_TILE_PY_IDS.has(tag) || tag === 'money' || tag === 'appeal') {
      return normalizeTile(choice) === normalizeTile(tag);
    }
    return null;
  }

  // Free university / free partner direct pick.
  if (inputKind === 'free_university' && choice) {
    if (tag === 'university') return normalizeUniversity(choice) === normalizeUniversity(base[1]);
    return null;
  }
  if (inputKind === 'free_partner' && choice) {
    if (tag === 'partner_zoo' || tag === 'partner') return choice === String(base[1] || '');
    return null;
  }

  // Archeologist bonus (`choice: 'q,r'`).
  if (inputKind === 'archeologistBonus' && choice.includes(',')) {
    if (tag === 'copy_uncovered_bonus') {
      const pyCells = canonicalCells([base[1]]);
      const goParts = choice.split(',').map(Number);
      if (pyCells === null || goParts.length !== 2 || goParts.some((n) => !Number.isFinite(n))) return null;
      return `${goParts[0]},${goParts[1]}` === pyCells;
    }
    return null;
  }

  // Continent marker reward (`target: continent, choice: reward`).
  if (inputKind === 'continentReward' && target && choice) {
    if (tag === 'claim_continent') {
      return String(base[1] || '') === target && String(base[2] || '') === choice;
    }
    if (tag === 'skip') return false;
    return null;
  }

  // Symbiosis copy (`choice: '<cardId>:<abilityIdx>'`).
  if (inputKind === 'symbiosis' && choice.includes(':')) {
    if (tag === 'copy') {
      const [cid, idx] = choice.split(':');
      return String(base[1] || '') === cid && String(base[2] ?? '') === String(idx ?? '');
    }
    return null;
  }

  // Return worker (`target: task`).
  if (pendingKind === 'returnWorker' && target) {
    if (tag === 'return_worker') return normalizeAssocTask(target) === normalizeAssocTask(base[1]);
    if (tag === 'skip') return false;
    return null;
  }

  // Clever / marineClever / attachMultiplier (`target: actionKind`).
  if (target && isActionKind(target) && (inputKind === 'clever' || inputKind === 'marineClever' || inputKind === 'marineCleverMove' || inputKind === 'attachMultiplier')) {
    if (tag === 'clever' || tag === 'multiplier') return String(base[1] || '') === target;
    if (tag === 'skip') return false;
    return null;
  }

  // Target player seat (`hypnosisTarget`, `pilferTarget`).
  if ((inputKind === 'hypnosisTarget' || inputKind === 'pilferTarget') && /^\d+$/.test(choice)) {
    if (tag === 'target') return Number(choice) === Number(base[1]);
    if (tag === 'skip') return false;
    return null;
  }

  // MarineSponsorThree (`money` / `discount` + `discard`).
  if (inputKind === 'marineSponsorThree') {
    const d = Array.isArray(command.discard) ? String(command.discard[0] || '') : '';
    if (choice === 'money') {
      if (tag === 'sponsor_discard_money') return d === String(base[1] || '');
      if (tag === 'sponsor_discard_coupon' || tag === 'skip') return false;
      return null;
    }
    if (choice === 'discount') {
      if (tag === 'sponsor_discard_coupon') return d === String(base[1] || '');
      if (tag === 'sponsor_discard_money' || tag === 'skip') return false;
      return null;
    }
  }

  // MarineSponsorFour (`discard` + `cards` or `slots`).
  if (inputKind === 'marineSponsorFour') {
    const d = Array.isArray(command.discard) ? String(command.discard[0] || '') : '';
    if (Array.isArray(command.cards) && command.cards.length > 0) {
      if (tag === 'sponsor_discard_play') {
        return d === String(base[1] || '') && String(command.cards[0]) === String(base[2] || '');
      }
      if (tag === 'sponsor_discard_snap' || tag === 'skip') return false;
      return null;
    }
    if (Array.isArray(command.slots) && command.slots.length > 0) {
      if (tag === 'sponsor_discard_snap') {
        return d === String(base[1] || '') && Number(command.slots[0]) === Number(base[2]);
      }
      if (tag === 'sponsor_discard_play' || tag === 'skip') return false;
      return null;
    }
  }

  // Expand enclosure (`enclosures: [goId], cells: [hex]`).
  if (inputKind === 'expandEnclosure' && Array.isArray(command.enclosures) && Array.isArray(command.cells)) {
    if (tag === 'expand_enclosure') {
      const goBid = Number(command.enclosures[0]);
      const goCells = canonicalCells(command.cells);
      const pyCells = canonicalCells(Array.isArray(base[2]) ? base[2] : [base[2]]);
      if (!Number.isFinite(goBid) || goCells === null || pyCells === null) return null;
      return goBid - 1 === Number(base[1]) && goCells === pyCells;
    }
    if (tag === 'skip') return false;
    return null;
  }

  // Sawing (`enclosures: [goId]`).
  if (inputKind === 'sawing' && Array.isArray(command.enclosures) && command.enclosures.length > 0) {
    const goEncs = command.enclosures;
    if (tag === 'sawing') {
      const enc = state?.players?.[preLive.you]?.enclosures?.find((e) => e.id === Number(goEncs[0]));
      if (!enc) return null;
      const goCells = canonicalCells(enc.cells);
      const pyCells = canonicalCells(base[1]);
      if (goCells === null || pyCells === null) return null;
      return goCells === pyCells;
    }
    if (tag === 'skip') return false;
    return null;
  }

  // Free build / posturing / engineer copy / sponsor building placement (`cells` without `buildings`).
  if (Array.isArray(command.cells) && command.cells.length > 0 && !Array.isArray(command.cards)) {
    const goCells = canonicalCells(command.cells);
    if (goCells === null) return null;
    if (tag === 'place' || tag === 'sponsor_building' || tag === 'engineer' || tag === 'build') {
      if (target && base.length >= 4 && typeof base[1] === 'string') {
        const goKind = normalizeBuildingKind(target.split(':')[0]);
        const pyKind = normalizeBuildingKind(base[1]);
        if (goKind && pyKind && goKind !== pyKind) return false;
      }
      const pyCellsRaw =
        base.length >= 4 && Array.isArray(base[3])
          ? base[3]
          : Array.isArray(base[1]) && Array.isArray(base[1][0])
            ? base[1]
            : base[base.length - 1];
      const pyCells = canonicalCells(pyCellsRaw);
      if (pyCells === null) return null;
      return goCells === pyCells;
    }
    if (tag === 'skip' || tag === 'done') return false;
  }

  // Animals (`play` / `aquarium_play` / `play_display` / `aquarium_play_display`).
  if (
    Array.isArray(command.cards) &&
    command.cards.length === 1 &&
    (command.mode === 'flock' || Array.isArray(command.enclosures) || command.allocation)
  ) {
    const cid = String(command.cards[0]);
    if (tag === 'play' || tag === 'aquarium_play' || tag === 'play_display' || tag === 'aquarium_play_display') {
      const pyCard = tag.endsWith('_display')
        ? resolveCardFromSlotOrId(base[1], state)
        : String(base[1] || '');
      if (!pyCard) return null;
      if (pyCard !== cid) return false;
      const housingMatch = getPlayerHousingCompare(command, base[2], state, preLive.you);
      if (housingMatch === null) return null;
      if (!housingMatch) return false;
      const modsMatch = compareAnimalMods(command, base.slice(3));
      return modsMatch;
    }
    if (tag === 'done' || tag === 'skip') return false;
    return null;
  }

  // Sponsors (`play` / `play_display` with optional `sponsor_discount`).
  if (
    (pendingKind === 'sponsorNext' || inputKind === 'marketing' || inputKind === 'tokenSponsor') &&
    Array.isArray(command.cards) &&
    command.cards.length === 1
  ) {
    const cid = String(command.cards[0]);
    if (tag === 'play' || tag === 'play_display') {
      const pyCard = tag === 'play_display' ? resolveCardFromSlotOrId(base[1], state) : String(base[1] || '');
      if (!pyCard) return null;
      if (pyCard !== cid) return false;
      const pyDiscount = base.includes('sponsor_discount');
      const goDiscount = !!command.sponsorDiscount;
      return pyDiscount === goDiscount;
    }
    if (tag === 'done' || tag === 'skip') return false;
    return null;
  }

  // Expedition discard person.
  if (inputKind === 'expedition' && choice === 'discard' && Array.isArray(command.cards)) {
    if (tag === 'discard_person') return String(command.cards[0] || '') === String(base[1] || '');
    if (tag === 'dive' || tag === 'skip') return false;
    return null;
  }

  // Digging (`choice: 'hand'` + `cards` or `choice: 'display'` + `slots`).
  if ((inputKind === 'digging' || inputKind === 'rescueDigging') && choice === 'hand' && Array.isArray(command.cards)) {
    if (tag === 'discard_hand') return String(command.cards[0] || '') === String(base[1] || '');
    if (tag === 'discard_display' || tag === 'skip') return false;
    return null;
  }
  if ((inputKind === 'digging' || inputKind === 'rescueDigging') && choice === 'display' && Array.isArray(command.slots)) {
    if (tag === 'discard_display') return Number(command.slots[0]) === Number(base[1]);
    if (tag === 'discard_hand' || tag === 'skip') return false;
    return null;
  }

  // Cards slot picks (`display`, `snap`, `mark`, `take`).
  if (Array.isArray(command.slots) && command.slots.length > 0 && !Array.isArray(command.cards)) {
    const goSlots = command.slots.map(Number).filter(Number.isFinite).sort((a, b) => a - b);
    if (tag === 'display' || tag === 'snap' || tag === 'mark' || tag === 'take') {
      const pySlot = Number(base[1]);
      if (!Number.isFinite(pySlot)) return null;
      return goSlots.length === 1 && goSlots[0] === pySlot;
    }
    if (tag === 'snap_two') {
      const pySlots = [Number(base[1]), Number(base[2])].sort((a, b) => a - b);
      return goSlots.length === 2 && goSlots[0] === pySlots[0] && goSlots[1] === pySlots[1];
    }
    if (tag === 'deck' || tag === 'deck_remaining' || tag === 'skip') return false;
    return null;
  }

  // Card list choices (`keep`, `discard`, `objective`, `sell`, `tuck`, `store_card`, `rescue`, `glide`, `pouch`, `adapt`, `shark_attack`, `take_small`, `pick`).
  if (Array.isArray(command.cards) && command.cards.length > 0) {
    const goCards = sortedStrings(command.cards);
    if (
      tag === 'keep' ||
      tag === 'discard' ||
      tag === 'glide' ||
      tag === 'pouch' ||
      tag === 'adapt' ||
      tag === 'shark_attack' ||
      tag === 'sell' ||
      tag === 'tuck' ||
      tag === 'store_card' ||
      tag === 'rescue' ||
      tag === 'pick' ||
      tag === 'discard_hand' ||
      tag === 'discard_final'
    ) {
      return arraysEqual(goCards, sortedStrings(base.slice(1)));
    }
    if (tag === 'take_small' || tag === 'take') {
      const pyCard = resolveCardFromSlotOrId(base[1], state);
      return pyCard !== null ? goCards.length === 1 && goCards[0] === pyCard : null;
    }
    if (tag === 'skip' || tag === 'done') return false;
    return null;
  }

  // Objective / rescue single card in `choice`.
  if (choice && (/^\d{3}$/.test(choice) || /^[A-Za-z0-9_]+$/.test(choice))) {
    if (tag === 'discard_final' || tag === 'rescue') {
      return choice === String(base[1] || '');
    }
  }

  return null;
}

/**
 * Direct Go-engine recommendation matching when `rec.command` is a Go `GameCommand` (not `pyopt:`).
 */
function matchCommandToGoRec(
  command: Record<string, unknown>,
  recCmd: Record<string, unknown>,
  recLabel: string,
): boolean | null {
  const kind = String(command.kind || '');
  const recKind = String(recCmd.kind || '');

  if (kind === 'action' && recCmd.action) {
    const actionMatch = String(command.action || '') === String(recCmd.action);
    const goMode = String(command.mode || 'normal') || 'normal';
    const recMode = typeof recCmd.mode === 'string' && recCmd.mode ? recCmd.mode : classifyLabelMode(recLabel);
    if (!actionMatch) return false;
    if (goMode !== recMode) return false;
    if (goMode === 'snap' && Array.isArray(command.slots) && Array.isArray(recCmd.slots)) {
      return arraysEqual(sortedStrings(command.slots), sortedStrings(recCmd.slots));
    }
    if (goMode === 'normal') {
      if (recCmd.boost !== undefined && Number(command.boost || 0) !== Number(recCmd.boost || 0)) {
        return false;
      }
      if (recCmd.discardBoost !== undefined && String(command.discardBoost || '') !== String(recCmd.discardBoost || '')) {
        return false;
      }
    }
    return true;
  }

  if (kind === recKind && kind === 'choice') {
    if (Array.isArray(command.tasks) && Array.isArray(recCmd.tasks)) {
      const a = command.tasks[0] as Record<string, unknown> | undefined;
      const b = recCmd.tasks[0] as Record<string, unknown> | undefined;
      if (!a || !b) return null;
      return (
        normalizeAssocTask(a.kind) === normalizeAssocTask(b.kind) &&
        normalizeUniversity(a.target || '') === normalizeUniversity(b.target || '') &&
        Number(a.tier ?? -1) === Number(b.tier ?? -1) &&
        Number(a.extraWorkers || 0) === Number(b.extraWorkers || 0) &&
        String(a.animal || '') === String(b.animal || '')
      );
    }
    if (Array.isArray(command.cards) && Array.isArray(recCmd.cards)) {
      return arraysEqual(sortedStrings(command.cards), sortedStrings(recCmd.cards));
    }
    if (Array.isArray(command.slots) && Array.isArray(recCmd.slots)) {
      return arraysEqual(sortedStrings(command.slots), sortedStrings(recCmd.slots));
    }
    if (command.choice !== undefined && recCmd.choice !== undefined) {
      return String(command.choice) === String(recCmd.choice);
    }
    if (command.target !== undefined && recCmd.target !== undefined) {
      return String(command.target) === String(recCmd.target);
    }
  }

  if (kind === 'actionDraft' && recKind === 'actionDraft') {
    return arraysEqual(sortedStrings(command.cards), sortedStrings(recCmd.cards));
  }

  return null;
}

/**
 * Returns the exact board sequence number evaluated by `hint`, preferring
 * `hintMeta.evaluatedSeq` (accurate for historical `atSeq=` backfills) over `hint.seq`.
 */
export function getHintEvaluatedSeq(hint: TrainingHint | null | undefined): number | null {
  if (!hint) return null;
  const evSeq = hint.hintMeta?.evaluatedSeq;
  if (typeof evSeq === 'number' && Number.isFinite(evSeq)) return Math.trunc(evSeq);
  if (typeof hint.seq === 'number' && Number.isFinite(hint.seq)) return Math.trunc(hint.seq);
  return null;
}

/**
 * Locates the backend's authoritative executed action receipt for `(seqAfter, seat)`
 * from `Envelope.lastExecutedAction` or `Envelope.recentExecutedActions` ring buffer.
 * Safely ignores `RT-58` redacted/empty receipts without crashing or misgrading.
 */
export function findExecutedActionForSeq(
  room: Pick<Envelope, 'lastExecutedAction' | 'recentExecutedActions'> | null | undefined,
  seqAfter: number,
  seat: number,
  seqBefore?: number,
): ExecutedAction | null {
  if (!room || seat < 0) return null;
  const isBaseUsable = (item: ExecutedAction | null | undefined): item is ExecutedAction =>
    !!item &&
    item.player === seat &&
    !item.redacted &&
    ((typeof item.pyKey === 'string' && item.pyKey.length > 0) ||
      (typeof item.optionIndex === 'number' && Number.isInteger(item.optionIndex) && item.optionIndex >= 0));
  const isExact = (item: ExecutedAction | null | undefined): item is ExecutedAction =>
    isBaseUsable(item) && item.seq === seqAfter;
  if (isExact(room.lastExecutedAction)) {
    return room.lastExecutedAction;
  }
  const recent = room.recentExecutedActions;
  if (Array.isArray(recent)) {
    for (let i = recent.length - 1; i >= 0; i -= 1) {
      const item = recent[i];
      if (isExact(item)) {
        return item;
      }
    }
    if (typeof seqBefore === 'number' && Number.isFinite(seqBefore)) {
      for (let i = recent.length - 1; i >= 0; i -= 1) {
        const item = recent[i];
        if (isBaseUsable(item) && item.seq > seqBefore && item.seq <= seqAfter) {
          return item;
        }
      }
    }
  }
  return null;
}

/**
 * Unified non-Top-1 move grading rule shared across authoritative, `evaluatePlayerMove`,
 * and `evaluateSequenceStep` paths (`RT-78` grading consistency fix).
 */
function gradeNonTop1Move(opts: {
  searched: boolean;
  rank: number; // 1-based rank (>= 2)
  winGap?: number | null;
  probGap?: number | null;
  agreementScore: number | null;
}): CoachFeedbackGrade {
  const { searched, rank, winGap, probGap, agreementScore } = opts;
  if (searched) {
    return (winGap !== undefined && winGap !== null && winGap <= 2.0) ||
      (rank <= 2 && (agreementScore === null || agreementScore >= 55))
      ? 'good'
      : 'diverge';
  }
  return rank <= 3 &&
    ((probGap !== undefined && probGap !== null && probGap <= 12) ||
      (agreementScore !== null && agreementScore >= 55))
    ? 'good'
    : 'diverge';
}

function finiteNum(v: unknown): number | null {
  return typeof v === 'number' && Number.isFinite(v) ? v : null;
}

function candidateEvalProbPct(c: HintCandidateMeta | null | undefined, searched: boolean): number | null {
  if (!c) return null;
  const evalP = finiteNum(c.evalProbPct);
  if (evalP !== null) return evalP;
  if (!searched) {
    return finiteNum(c.priorProbPct);
  }
  return null;
}

interface AuthoritativeMatchResult {
  candidate: HintCandidateMeta;
  rank: number;
  inTopK: boolean;
  top1Candidate: HintCandidateMeta | null;
}

function matchAuthoritativeCandidate(
  hint: TrainingHint,
  executed: ExecutedAction,
): AuthoritativeMatchResult | null {
  const all = hint.hintMeta?.allCandidates;
  const topK = hint.hintMeta?.candidates;
  const pool = all?.length ? all : topK?.length ? topK : null;
  if (!pool?.length) return null;

  const top1Candidate =
    pool.find((c) => c.rank === 1) ??
    topK?.find((c) => c.rank === 1) ??
    pool[0] ??
    null;

  let matched: HintCandidateMeta | undefined;
  if (executed.pyKey) {
    matched = pool.find((c) => typeof c.pyKey === 'string' && c.pyKey === executed.pyKey);
  }
  if (!matched && typeof executed.optionIndex === 'number' && Number.isInteger(executed.optionIndex)) {
    matched = pool.find((c) => c.optionIndex === executed.optionIndex);
  }
  if (!matched) return null;

  const rank = Number.isInteger(matched.rank) && matched.rank >= 1 ? matched.rank : pool.indexOf(matched) + 1;
  const inTopK = !topK?.length
    ? rank <= Math.max(1, hint.recommendations?.length || 3)
    : topK.some(
        (c) =>
          (matched!.pyKey && c.pyKey === matched!.pyKey) ||
          (typeof matched!.optionIndex === 'number' && c.optionIndex === matched!.optionIndex),
      );
  return { candidate: matched, rank, inTopK, top1Candidate };
}

function computeAgreementFromCandidate(
  searched: boolean,
  matched: HintCandidateMeta,
  top1: HintCandidateMeta | null,
  rank: number,
  top1SearchWinPct: number | null,
  top1SearchQ: number | null,
  top1ProbPct: number | null,
): {
  grade: CoachFeedbackGrade;
  agreementScore: number | null;
  chosenProbPct: number | null;
  searchWinPct: number | null;
  searchQGap: number | null;
  scoreGap: number | undefined;
} {
  const chosenSearchWin = finiteNum(matched.searchWinPct);
  const chosenSearchQ = finiteNum(matched.searchQ);
  const chosenEvalProb = candidateEvalProbPct(matched, searched);
  const effectiveTop1Prob = candidateEvalProbPct(top1, searched) ?? top1ProbPct;
  const searchQGap =
    searched && top1SearchQ !== null && chosenSearchQ !== null
      ? Math.max(0, Number((top1SearchQ - chosenSearchQ).toFixed(3)))
      : null;

  if (rank === 1) {
    return {
      grade: 'top1',
      agreementScore: 100,
      chosenProbPct: chosenEvalProb ?? effectiveTop1Prob,
      searchWinPct: chosenSearchWin,
      searchQGap: 0,
      scoreGap: 0,
    };
  }

  // Search mode: evaluate strictly in search space (evalProbPct / searchWinPct), NEVER 0-sim priorProbPct!
  if (searched) {
    const winGap =
      top1SearchWinPct !== null && chosenSearchWin !== null
        ? Math.max(0, Number((top1SearchWinPct - chosenSearchWin).toFixed(1)))
        : undefined;
    let agreementScore: number | null = null;
    if (chosenEvalProb !== null && effectiveTop1Prob !== null && effectiveTop1Prob > 0) {
      agreementScore = Math.round(Math.max(0, Math.min(99, (chosenEvalProb / Math.max(1e-6, effectiveTop1Prob)) * 100)));
    } else if (winGap !== undefined) {
      agreementScore = Math.round(Math.max(0, Math.min(99, 100 - winGap * 8)));
    }
    const grade = gradeNonTop1Move({
      searched: true,
      rank,
      winGap,
      agreementScore,
    });
    return {
      grade,
      agreementScore,
      chosenProbPct: chosenEvalProb,
      searchWinPct: chosenSearchWin,
      searchQGap,
      scoreGap: winGap,
    };
  }

  // 0-sim prior policy mode: use exact evalProbPct / priorProbPct ratio.
  const probGap =
    effectiveTop1Prob !== null && chosenEvalProb !== null
      ? Math.max(0, Number((effectiveTop1Prob - chosenEvalProb).toFixed(1)))
      : undefined;
  const agreementScore =
    chosenEvalProb !== null && effectiveTop1Prob !== null && effectiveTop1Prob > 0
      ? Math.round(Math.max(0, Math.min(99, (chosenEvalProb / Math.max(1e-6, effectiveTop1Prob)) * 100)))
      : null;
  const grade = gradeNonTop1Move({
    searched: false,
    rank,
    probGap,
    agreementScore,
  });
  return {
    grade,
    agreementScore,
    chosenProbPct: chosenEvalProb,
    searchWinPct: null,
    searchQGap: null,
    scoreGap: probGap,
  };
}

function matchSemanticFromAllCandidates(
  command: Record<string, unknown>,
  preLive: Envelope,
  hint: TrainingHint,
): AuthoritativeMatchResult | null {
  const all = hint.hintMeta?.allCandidates;
  if (!all?.length) return null;
  const topK = hint.hintMeta?.candidates;
  const top1Candidate =
    all.find((c) => c.rank === 1) ??
    topK?.find((c) => c.rank === 1) ??
    all[0] ??
    null;

  // `allCandidates` is sorted by rank 1..N; pick the highest-ranked matching candidate
  // (e.g., step 1 of `py_project_cube` where the player chose project+tier before cube removal).
  for (let i = 0; i < all.length; i += 1) {
    const cand = all[i];
    const pyKey = safeParseJsonArray(cand.pyKey);
    if (!pyKey) continue;
    const verdict = matchCommandToPyKey(command, pyKey, preLive, cand.label || '');
    if (verdict === true) {
      const rank = Number.isInteger(cand.rank) && cand.rank >= 1 ? cand.rank : i + 1;
      const inTopK = !topK?.length
        ? rank <= Math.max(1, hint.recommendations?.length || 3)
        : topK.some(
            (c) =>
              (cand.pyKey && c.pyKey === cand.pyKey) ||
              (typeof cand.optionIndex === 'number' && c.optionIndex === cand.optionIndex),
          );
      return { candidate: cand, rank, inTopK, top1Candidate };
    }
  }
  return null;
}

/**
 * Compares the player's submitted command against the cached `hint` for `preLive.seq`.
 * - Priority 1: Backend's authoritative `Envelope.lastExecutedAction` / `recentExecutedActions` + `hintMeta.allCandidates` / `candidates`.
 * - Priority 2: Fixed local semantic matcher (`matchCommandToPyKey` / `matchCommandToGoRec`) over `allCandidates` & Top-K recs.
 * - Safety guarantee: if NO recommendation maps into a recognized comparable schema, returns `null` rather than emitting a false mismatch.
 */
export function evaluatePlayerMove(
  command: Record<string, unknown>,
  preLive: Envelope | null | undefined,
  hint: TrainingHint | null | undefined,
  nextRoom?: Envelope | null,
  resolveCard?: (id: string) => ReferenceCard | undefined,
): EvaluatedMoveFeedback | null {
  if (!preLive || !hint || !hint.recommendations?.length) return null;
  if (getHintEvaluatedSeq(hint) !== preLive.seq) return null;
  const kind = String(command.kind || '');
  if (kind === 'undo' || kind === 'confirmTurn') return null;

  const recs = hint.recommendations;
  const top = recs[0];
  const topSummary = top.label || 'AI 首选建议';
  const chosenSummary = summarizePlayerCommand(command, preLive.state, resolveCard);
  const searched = !!hint.hintMeta?.searched;
  const top1Meta = matchCandidateMeta(hint, top, 0);
  const top1SearchWinPct =
    finiteNum(hint.hintMeta?.rootSearchWinPct) ?? top1Meta?.searchWinPct ?? null;
  const top1SearchQ =
    finiteNum(hint.hintMeta?.rootSearchQ) ?? top1Meta?.searchQ ?? null;
  const top1ProbPct = getCandidateProbPct(hint, top, 0);

  // Priority 1: authoritative backend execution receipt
  if (nextRoom) {
    const executed = findExecutedActionForSeq(nextRoom, nextRoom.seq, preLive.you, preLive.seq);
    if (executed) {
      const auth = matchAuthoritativeCandidate(hint, executed);
      if (auth) {
        const res = computeAgreementFromCandidate(
          searched,
          auth.candidate,
          auth.top1Candidate,
          auth.rank,
          top1SearchWinPct,
          top1SearchQ,
          top1ProbPct,
        );
        return {
          grade: res.grade,
          chosenSummary,
          topSummary,
          scoreGap: res.scoreGap,
        };
      }
      // Authoritative receipt existed, allCandidates absent, and move is outside Top-K candidates:
      if (hint.hintMeta?.candidates?.length) {
        return {
          grade: 'diverge',
          chosenSummary,
          topSummary,
        };
      }
    }
  }

  // Priority 1.5: semantic match over full `allCandidates` when authoritative receipt is absent (e.g. `py_project_cube` step 1).
  const semAll = matchSemanticFromAllCandidates(command, preLive, hint);
  if (semAll) {
    const res = computeAgreementFromCandidate(
      searched,
      semAll.candidate,
      semAll.top1Candidate,
      semAll.rank,
      top1SearchWinPct,
      top1SearchQ,
      top1ProbPct,
    );
    return {
      grade: res.grade,
      chosenSummary,
      topSummary,
      scoreGap: res.scoreGap,
    };
  }

  const playerChoice = typeof command.choice === 'string' ? command.choice : '';
  const playerIsPyopt = playerChoice.startsWith('pyopt:');

  let matchedIndex = -1;
  let comparableCount = 0;

  for (let i = 0; i < recs.length; i += 1) {
    const rec = recs[i];
    const recCmd = (rec.command || {}) as Record<string, unknown>;
    const recChoice = typeof recCmd.choice === 'string' ? recCmd.choice : '';

    let verdict: boolean | null = null;
    if (playerIsPyopt && recChoice.startsWith('pyopt:')) {
      verdict = playerChoice === recChoice;
    } else if (recChoice.startsWith('pyopt:')) {
      const pyKey = safeParseJsonArray(rec.pyKey ?? recCmd.target);
      if (pyKey) {
        verdict = matchCommandToPyKey(command, pyKey, preLive, rec.label || '');
      }
    } else {
      verdict = matchCommandToGoRec(command, recCmd, rec.label || '');
    }

    if (verdict !== null) {
      comparableCount += 1;
      if (verdict === true && matchedIndex === -1) {
        matchedIndex = i;
      }
    }
  }

  if (matchedIndex === -1 && comparableCount === 0) {
    return null;
  }

  if (matchedIndex === 0) {
    return {
      grade: 'top1',
      chosenSummary,
      topSummary,
      scoreGap: 0,
    };
  }

  if (matchedIndex > 0) {
    const cm = matchCandidateMeta(hint, recs[matchedIndex], matchedIndex);
    const chosenProbPct = getCandidateProbPct(hint, recs[matchedIndex], matchedIndex);
    const chosenSearchWin = cm?.searchWinPct ?? null;
    const winGap =
      searched && top1SearchWinPct !== null && chosenSearchWin !== null
        ? Math.max(0, Number((top1SearchWinPct - chosenSearchWin).toFixed(1)))
        : undefined;
    const probGap =
      !searched && top1ProbPct !== null && chosenProbPct !== null
        ? Math.max(0, Number((top1ProbPct - chosenProbPct).toFixed(1)))
        : undefined;
    const agreementScore =
      chosenProbPct !== null && top1ProbPct !== null && top1ProbPct > 0
        ? Math.round(Math.max(0, Math.min(99, (chosenProbPct / Math.max(1e-6, top1ProbPct)) * 100)))
        : winGap !== undefined
          ? Math.round(Math.max(0, Math.min(99, 100 - winGap * 8)))
          : null;
    const grade = gradeNonTop1Move({
      searched,
      rank: matchedIndex + 1,
      winGap,
      probGap,
      agreementScore,
    });
    return {
      grade,
      chosenSummary,
      topSummary,
      scoreGap: searched ? winGap : probGap,
    };
  }

  return {
    grade: 'diverge',
    chosenSummary,
    topSummary,
  };
}

/**
 * Checks whether before/after valuation heads are on the same compatible scale.
 * Same-head pairs: `v_obs` <-> `expected_vobs_zero_leak` <-> `v_obs_multiseat_zero_leak`.
 * Legacy mismatched pairs (e.g. `v_obs` vs `v_world` / `determinize_vworld`) return `false`.
 */
export function areValuationHeadsComparable(
  startSource: string | null | undefined,
  endSource: string | null | undefined,
): boolean {
  const a = String(startSource || '').toLowerCase();
  const b = String(endSource || '').toLowerCase();
  if (!a || !b) return true;
  const isWorldA = a.includes('v_world') || a.includes('vworld');
  const isWorldB = b.includes('v_world') || b.includes('vworld');
  if (isWorldA !== isWorldB) return false;
  return true;
}

/**
 * Extracts accurate root winrate %, search root winrate %, head source, expected rank, `nPlayers`, and `V_obs` forecasts.
 * Priority: `hintMeta.winratePct` -> `hintMeta.vObs.winrate` -> `reasons` regex.
 * `rootSearchWinPct` / `rootSearchQ` are exposed separately when `hintMeta.searched === true` so UI never contradicts Candidate #1.
 */
export function extractRootWinrate(hint: TrainingHint | null | undefined): RootWinrateInfo {
  const meta = hint?.hintMeta;
  const vObs = meta?.vObs;
  const searched = !!meta?.searched;

  let winrate: number | null = null;
  if (typeof meta?.winratePct === 'number' && Number.isFinite(meta.winratePct)) {
    winrate = meta.winratePct;
  } else if (typeof vObs?.winrate === 'number' && Number.isFinite(vObs.winrate)) {
    winrate = vObs.winrate <= 1 && vObs.winrate >= 0 ? vObs.winrate * 100 : vObs.winrate;
  }

  const topCand = meta?.candidates?.find((c) => c.rank === 1) ?? meta?.candidates?.[0];
  const rootSearchWinPct = searched
    ? finiteNum(meta?.rootSearchWinPct) ?? (topCand?.searched ? finiteNum(topCand.searchWinPct) : null)
    : null;
  const rootSearchQ = searched
    ? finiteNum(meta?.rootSearchQ) ?? (topCand?.searched ? finiteNum(topCand.searchQ) : null)
    : null;
  const headSource = typeof vObs?.source === 'string' && vObs.source ? vObs.source : null;

  let expectedRank: number | null =
    typeof meta?.expectedRank === 'number' && Number.isFinite(meta.expectedRank)
      ? meta.expectedRank
      : null;

  const nPlayers =
    typeof meta?.nPlayers === 'number' && Number.isFinite(meta.nPlayers) && meta.nPlayers >= 2
      ? meta.nPlayers
      : null;

  const recs = hint?.recommendations || [];
  for (const rec of recs) {
    const parsed = parseRecommendationMeta(rec);
    if (winrate === null && parsed.winPct !== null) {
      winrate = parsed.winPct;
    }
    if (expectedRank === null && parsed.expRank !== null) {
      expectedRank = parsed.expRank;
    }
    if (winrate !== null && expectedRank !== null) break;
  }

  const vMgnMean =
    typeof vObs?.v_mgn_mean === 'number' && Number.isFinite(vObs.v_mgn_mean)
      ? vObs.v_mgn_mean
      : null;
  const remTurnsHat =
    typeof vObs?.rem_turns_hat === 'number' && Number.isFinite(vObs.rem_turns_hat)
      ? vObs.rem_turns_hat
      : null;
  const remBreaksHat =
    typeof vObs?.rem_breaks_hat === 'number' && Number.isFinite(vObs.rem_breaks_hat)
      ? vObs.rem_breaks_hat
      : null;

  return {
    winrate,
    rootSearchWinPct,
    rootSearchQ,
    searched,
    headSource,
    expectedRank,
    nPlayers,
    vMgnMean,
    remTurnsHat,
    remBreaksHat,
  };
}

/**
 * Formats winrate for 2P vs 3P/4P multi-seat display:
 * - 2P: `胜率 XX.X%`
 * - 3P/4P: `夺冠 XX.X%（第 X.XX 名）` (or `夺冠 XX.X%` if rank absent)
 */
export function formatWinrateMetric(
  winrate: number | null | undefined,
  nPlayers: number | null | undefined = 2,
  expectedRank?: number | null,
): string {
  if (typeof winrate !== 'number' || !Number.isFinite(winrate)) return '—';
  const n = typeof nPlayers === 'number' && Number.isFinite(nPlayers) ? nPlayers : 2;
  if (n >= 3) {
    if (typeof expectedRank === 'number' && Number.isFinite(expectedRank)) {
      return `夺冠 ${winrate.toFixed(1)}%（第 ${expectedRank.toFixed(2)} 名）`;
    }
    return `夺冠 ${winrate.toFixed(1)}%`;
  }
  return `胜率 ${winrate.toFixed(1)}%`;
}

/**
 * Builds `GET /api/rooms/{code}/hint?evalOnly=1&atSeq=<seq>&compute=<cpu|gpu>`
 * for exact zero-leak same-head evaluation right after a choice or irreversible node.
 * Respects `gpuLocked` from backend metadata (forces `compute=cpu` when locked).
 */
export function buildEvalOnlyHintUrl(
  code: string,
  atSeq: number,
  room: Pick<Envelope, 'botCompute'> | null | undefined,
  meta?: RuntimeHealthMetadata | null,
): string {
  const safeSeq = Math.max(0, Math.trunc(atSeq));
  const compute = isGpuLocked(meta) || room?.botCompute === 'cpu' ? 'cpu' : 'gpu';
  return `/api/rooms/${encodeURIComponent(code)}/hint?evalOnly=1&atSeq=${safeSeq}&compute=${compute}`;
}

function getCandidateProbPct(
  hint: TrainingHint,
  rec: HintRecommendation,
  idx: number,
): number | null {
  const searched = !!hint.hintMeta?.searched;
  const cMeta = matchCandidateMeta(hint, rec, idx);
  // CRITICAL: when search is enabled, prefer search posterior `evalProbPct` — NEVER fall back to 0-sim `priorProbPct`!
  if (cMeta?.evalProbPct !== null && cMeta?.evalProbPct !== undefined) {
    return cMeta.evalProbPct;
  }
  if (typeof rec.evalProbPct === 'number' && Number.isFinite(rec.evalProbPct)) {
    return rec.evalProbPct;
  }
  if (searched) {
    return null;
  }
  if (cMeta?.priorProbPct !== null && cMeta?.priorProbPct !== undefined) {
    return cMeta.priorProbPct;
  }
  const parsed = parseRecommendationMeta(rec);
  if (parsed.policyProbPct !== null) return parsed.policyProbPct;
  if (rec.scoreKind !== 'search_win_pct' && Number.isFinite(rec.score) && rec.score >= 0 && rec.score <= 100) {
    return rec.score;
  }
  return null;
}

/**
 * Evaluates a single human choice in real time against `preHint`:
 * - Priority 1: Backend's authoritative `Envelope.lastExecutedAction` / `recentExecutedActions` + `hintMeta.allCandidates` / `candidates`.
 * - Priority 2: Fixed local semantic matcher (`matchCommandToPyKey` / `matchCommandToGoRec`).
 * - Never fabricates fake `(100 - sumTopK)/2` percentages for moves outside Top-K.
 */
export function evaluateSequenceStep(
  command: Record<string, unknown>,
  preLive: Envelope | null | undefined,
  preHint: TrainingHint | null | undefined,
  seqAfter: number,
  nextRoom?: Envelope | null,
  resolveCard?: (id: string) => ReferenceCard | undefined,
): SequenceStepRecord {
  const seqBefore = preLive?.seq ?? Math.max(0, seqAfter - 1);
  const moveSummary = summarizePlayerCommand(command, preLive?.state, resolveCard);
  const hasValidHint =
    !!preLive &&
    !!preHint &&
    !!preHint.recommendations?.length &&
    getHintEvaluatedSeq(preHint) === preLive.seq;
  const preRoot = hasValidHint ? extractRootWinrate(preHint) : null;
  const preWinrate = preRoot?.winrate ?? null;
  const preHeadSource = preRoot?.headSource ?? null;

  if (!hasValidHint || !preHint || !preLive) {
    return {
      seqBefore,
      seqAfter,
      moveSummary,
      grade: 'unknown',
      agreementScore: null,
      chosenProbPct: null,
      top1ProbPct: null,
      top1Label: null,
      preWinrate,
      postWinrate: null,
      stepDelta: null,
      matchedBy: 'unmatched',
      preHeadSource,
      postHeadSource: null,
    };
  }

  const recs = preHint.recommendations;
  const top = recs[0];
  const top1Label = top.label || 'AI 首选建议';
  const searched = !!preHint.hintMeta?.searched;
  const top1ProbPct = getCandidateProbPct(preHint, top, 0);
  const top1SearchWinPct = preRoot?.rootSearchWinPct ?? null;
  const top1SearchQ = preRoot?.rootSearchQ ?? null;

  // Priority 1: Authoritative O(1) lookup via backend `lastExecutedAction` / `recentExecutedActions`.
  if (nextRoom) {
    const executed = findExecutedActionForSeq(nextRoom, seqAfter, preLive.you, seqBefore);
    if (executed) {
      const auth = matchAuthoritativeCandidate(preHint, executed);
      if (auth) {
        const res = computeAgreementFromCandidate(
          searched,
          auth.candidate,
          auth.top1Candidate,
          auth.rank,
          top1SearchWinPct,
          top1SearchQ,
          top1ProbPct,
        );
        return {
          seqBefore,
          seqAfter,
          moveSummary,
          grade: res.grade,
          agreementScore: res.agreementScore,
          chosenProbPct: res.chosenProbPct,
          top1ProbPct: candidateEvalProbPct(auth.top1Candidate, searched) ?? top1ProbPct,
          top1Label,
          preWinrate,
          postWinrate: null,
          stepDelta: null,
          matchedBy: 'authoritative',
          outsideTopK: !auth.inTopK,
          evalMode: searched ? 'search' : 'prior',
          searchWinPct: res.searchWinPct,
          searchTop1WinPct: top1SearchWinPct,
          searchQGap: res.searchQGap,
          preHeadSource,
          postHeadSource: null,
        };
      }
      // Authoritative receipt existed, but `allCandidates` was not provided so it's outside Top-K.
      if (preHint.hintMeta?.candidates?.length) {
        return {
          seqBefore,
          seqAfter,
          moveSummary,
          grade: 'diverge',
          agreementScore: null,
          chosenProbPct: null,
          top1ProbPct,
          top1Label,
          preWinrate,
          postWinrate: null,
          stepDelta: null,
          matchedBy: 'outside_topk',
          outsideTopK: true,
          evalMode: searched ? 'search' : 'prior',
          searchWinPct: null,
          searchTop1WinPct: top1SearchWinPct,
          searchQGap: null,
          preHeadSource,
          postHeadSource: null,
        };
      }
    }
  }

  // Priority 1.5: Semantic scan over full `allCandidates` when authoritative receipt is absent (e.g. `py_project_cube` step 1).
  const semAll = matchSemanticFromAllCandidates(command, preLive, preHint);
  if (semAll) {
    const res = computeAgreementFromCandidate(
      searched,
      semAll.candidate,
      semAll.top1Candidate,
      semAll.rank,
      top1SearchWinPct,
      top1SearchQ,
      top1ProbPct,
    );
    return {
      seqBefore,
      seqAfter,
      moveSummary,
      grade: res.grade,
      agreementScore: res.agreementScore,
      chosenProbPct: res.chosenProbPct,
      top1ProbPct: candidateEvalProbPct(semAll.top1Candidate, searched) ?? top1ProbPct,
      top1Label,
      preWinrate,
      postWinrate: null,
      stepDelta: null,
      matchedBy: 'fallback',
      outsideTopK: !semAll.inTopK,
      evalMode: searched ? 'search' : 'prior',
      searchWinPct: res.searchWinPct,
      searchTop1WinPct: top1SearchWinPct,
      searchQGap: res.searchQGap,
      preHeadSource,
      postHeadSource: null,
    };
  }

  // Priority 2: Fixed local semantic matcher fallback (for legacy Go rooms or pre-upgrade payloads).
  const playerChoice = typeof command.choice === 'string' ? command.choice : '';
  const playerIsPyopt = playerChoice.startsWith('pyopt:');

  let matchedIndex = -1;
  let comparableCount = 0;

  for (let i = 0; i < recs.length; i += 1) {
    const rec = recs[i];
    const recCmd = (rec.command || {}) as Record<string, unknown>;
    const recChoice = typeof recCmd.choice === 'string' ? recCmd.choice : '';

    let verdict: boolean | null = null;
    if (playerIsPyopt && recChoice.startsWith('pyopt:')) {
      verdict = playerChoice === recChoice;
    } else if (recChoice.startsWith('pyopt:')) {
      const pyKey = safeParseJsonArray(rec.pyKey ?? recCmd.target);
      if (pyKey) {
        verdict = matchCommandToPyKey(command, pyKey, preLive, rec.label || '');
      }
    } else {
      verdict = matchCommandToGoRec(command, recCmd, rec.label || '');
    }

    if (verdict !== null) {
      comparableCount += 1;
      if (verdict === true && matchedIndex === -1) {
        matchedIndex = i;
      }
    }
  }

  if (matchedIndex === -1 && comparableCount === 0) {
    return {
      seqBefore,
      seqAfter,
      moveSummary,
      grade: 'unknown',
      agreementScore: null,
      chosenProbPct: null,
      top1ProbPct,
      top1Label,
      preWinrate,
      postWinrate: null,
      stepDelta: null,
      matchedBy: 'unmatched',
      evalMode: searched ? 'search' : 'prior',
      preHeadSource,
      postHeadSource: null,
    };
  }

  if (matchedIndex === 0) {
    return {
      seqBefore,
      seqAfter,
      moveSummary,
      grade: 'top1',
      agreementScore: 100,
      chosenProbPct: top1ProbPct,
      top1ProbPct,
      top1Label,
      preWinrate,
      postWinrate: null,
      stepDelta: null,
      matchedBy: 'fallback',
      outsideTopK: false,
      evalMode: searched ? 'search' : 'prior',
      searchWinPct: top1SearchWinPct,
      searchTop1WinPct: top1SearchWinPct,
      searchQGap: 0,
      preHeadSource,
      postHeadSource: null,
    };
  }

  if (matchedIndex > 0) {
    const cm = matchCandidateMeta(preHint, recs[matchedIndex], matchedIndex);
    const chosenProbPct = getCandidateProbPct(preHint, recs[matchedIndex], matchedIndex);
    const chosenSearchWin = cm?.searchWinPct ?? null;
    const winGap =
      searched && top1SearchWinPct !== null && chosenSearchWin !== null
        ? Math.max(0, Number((top1SearchWinPct - chosenSearchWin).toFixed(1)))
        : null;
    const agreementScore =
      chosenProbPct !== null && top1ProbPct !== null && top1ProbPct > 0
        ? Math.round(Math.max(0, Math.min(99, (chosenProbPct / Math.max(1e-6, top1ProbPct)) * 100)))
        : winGap !== null
          ? Math.round(Math.max(0, Math.min(99, 100 - winGap * 8)))
          : null;
    const scoreGap =
      !searched && top1ProbPct !== null && chosenProbPct !== null
        ? Math.max(0, Number((top1ProbPct - chosenProbPct).toFixed(1)))
        : undefined;
    const grade = gradeNonTop1Move({
      searched,
      rank: matchedIndex + 1,
      winGap,
      probGap: scoreGap,
      agreementScore,
    });

    return {
      seqBefore,
      seqAfter,
      moveSummary,
      grade,
      agreementScore,
      chosenProbPct,
      top1ProbPct,
      top1Label,
      preWinrate,
      postWinrate: null,
      stepDelta: null,
      matchedBy: 'fallback',
      outsideTopK: false,
      evalMode: searched ? 'search' : 'prior',
      searchWinPct: chosenSearchWin,
      searchTop1WinPct: top1SearchWinPct,
      searchQGap:
        searched && top1SearchQ !== null && cm?.searchQ !== null && cm?.searchQ !== undefined
          ? Math.max(0, Number((top1SearchQ - cm.searchQ).toFixed(3)))
          : null,
      preHeadSource,
      postHeadSource: null,
    };
  }

  // Recognizable move outside Top-K without `allCandidates`: DO NOT fabricate a fake residual %!
  return {
    seqBefore,
    seqAfter,
    moveSummary,
    grade: 'diverge',
    agreementScore: null,
    chosenProbPct: null,
    top1ProbPct,
    top1Label,
    preWinrate,
    postWinrate: null,
    stepDelta: null,
    matchedBy: 'outside_topk',
    outsideTopK: true,
    evalMode: searched ? 'search' : 'prior',
    searchWinPct: null,
    searchTop1WinPct: top1SearchWinPct,
    searchQGap: null,
    preHeadSource,
    postHeadSource: null,
  };
}

/**
 * Finalizes an active reversible/sub-step sequence upon crossing an irreversible node.
 * - Explicitly tracks `unmatchedStepCount` (never silently hides unmatched steps in the denominator).
 * - Checks before/after head comparability so cross-head noise never misgrades an AI Top-1 move as a blunder.
 */
export function finalizeSequenceEval(
  seq: ActiveSequence,
  endSeq: number,
  endWinrate: number | null,
  endExpectedRank: number | null,
  triggerReason: string,
  opts?: { endHeadSource?: string | null; coachMode?: CoachMode },
): CompletedSequenceEval {
  const startWinrate = seq.anchorWinrate ?? seq.steps[0]?.preWinrate ?? null;
  const startHeadSource = seq.anchorHeadSource ?? seq.steps[0]?.preHeadSource ?? null;
  const endHeadSource = opts?.endHeadSource ?? seq.steps[seq.steps.length - 1]?.postHeadSource ?? null;
  const valuationComparable = areValuationHeadsComparable(startHeadSource, endHeadSource);
  const headNote = valuationComparable ? null : '前后估值口径不一致，已跳过跨口径差值判定';

  const totalDelta =
    valuationComparable && startWinrate !== null && endWinrate !== null
      ? Number((endWinrate - startWinrate).toFixed(1))
      : null;

  const comparableSteps = seq.steps.filter((s) => s.matchedBy !== 'unmatched' && s.grade !== 'unknown');
  const unmatchedStepCount = seq.steps.length - comparableSteps.length;
  const scoredSteps = comparableSteps.filter((s) => s.agreementScore !== null);
  const evaluatedStepCount = comparableSteps.length;
  const top1Count = comparableSteps.filter((s) => s.grade === 'top1').length;

  // Honest agreement %: if some comparable steps were outside Top-K without `allCandidates` (`agreementScore === null`),
  // only average steps with real scores when ALL comparable steps have scores; otherwise compute honest top-1/scored ratio.
  let agreementPct: number | null = null;
  if (evaluatedStepCount > 0 && scoredSteps.length === evaluatedStepCount) {
    agreementPct = Math.round(
      scoredSteps.reduce((sum, s) => sum + (s.agreementScore ?? 0), 0) / evaluatedStepCount,
    );
  } else if (evaluatedStepCount > 0 && scoredSteps.length > 0) {
    // Include outside-TopK steps as 0 rather than dropping them from the denominator!
    const sum = comparableSteps.reduce((acc, s) => acc + (s.agreementScore ?? 0), 0);
    agreementPct = Math.round(sum / evaluatedStepCount);
  }

  const allStepsMatchedTop1 =
    seq.steps.length > 0 && unmatchedStepCount === 0 && top1Count === seq.steps.length;

  let overallGrade: WinrateMoveGrade;
  let finalHeadNote = headNote;
  if (allStepsMatchedTop1) {
    overallGrade = 'top1';
    if (!finalHeadNote && totalDelta !== null && totalDelta <= -3.0) {
      finalHeadNote = '已走 AI 一选；胜率回落源于对手响应或抽牌/休息波动';
    }
  } else if (totalDelta !== null) {
    if (totalDelta >= 1.5) overallGrade = 'good';
    else if (totalDelta >= -1.5) overallGrade = agreementPct !== null && agreementPct >= 85 && unmatchedStepCount === 0 ? 'good' : 'steady';
    else if (totalDelta >= -4.5) overallGrade = 'inaccurate';
    else overallGrade = 'blunder';
  } else if (agreementPct !== null) {
    if (agreementPct >= 90 && unmatchedStepCount === 0) overallGrade = 'top1';
    else if (agreementPct >= 70) overallGrade = 'good';
    else if (agreementPct >= 45) overallGrade = 'steady';
    else if (agreementPct >= 25) overallGrade = 'inaccurate';
    else overallGrade = 'blunder';
  } else if (evaluatedStepCount > 0 && comparableSteps.every((s) => s.outsideTopK)) {
    overallGrade = 'inaccurate';
  } else {
    overallGrade = 'unknown';
  }

  return {
    anchorSeq: seq.anchorSeq,
    endSeq,
    stepCount: seq.steps.length,
    triggerReason,
    startWinrate,
    endWinrate,
    totalDelta,
    startExpectedRank: seq.anchorExpectedRank,
    endExpectedRank,
    agreementPct,
    top1Count,
    evaluatedStepCount,
    unmatchedStepCount,
    overallGrade,
    steps: [...seq.steps],
    showDetails: false,
    coachMode: opts?.coachMode,
    valuationComparable,
    headNote: finalHeadNote,
  };
}

/**
 * Builds the `GET /api/rooms/{code}/hint` URL with `18796` per-request budget/compute linkage:
 * - Respects `isGpuLocked(meta)`: forces `compute=cpu` whenever training holds `.coop_locks`.
 * - In `'winrate'` (silent spoiler-free sampling): defaults `'room'` to `budget=low`.
 * - In `'coach'` / `'ondemand'`: omits `budget` when `coachBudgetMode === 'room'` so `18796`
 *   auto-links `room.botBudget`.
 */
export function buildHintUrl(
  code: string,
  room: Pick<Envelope, 'botBudget' | 'botCompute' | 'engine'> | null | undefined,
  mode: CoachMode,
  coachBudgetMode: CoachBudgetMode = 'room',
  topK?: number,
  meta?: RuntimeHealthMetadata | null,
): string {
  const params = new URLSearchParams();
  const compute = isGpuLocked(meta) || room?.botCompute === 'cpu' ? 'cpu' : 'gpu';
  if (mode === 'winrate') {
    const budget = coachBudgetMode === 'room' ? 'low' : coachBudgetMode;
    params.set('budget', budget);
    params.set('compute', compute);
  } else {
    if (coachBudgetMode !== 'room') {
      params.set('budget', coachBudgetMode);
    }
    params.set('compute', compute);
  }
  if (typeof topK === 'number' && Number.isInteger(topK) && topK >= 1 && topK <= 5) {
    params.set('topK', String(topK));
  }
  const qs = params.toString();
  return `/api/rooms/${encodeURIComponent(code)}/hint${qs ? `?${qs}` : ''}`;
}

/**
 * Builds `GET /api/rooms/{code}/hint?atSeq=<seqBefore>&budget=...&compute=...` for retroactive
 * candidate evaluation whenever the player acted faster than the pre-move hint returned.
 * Caps heavy CPU backfills safely so multi-step settlements never stall while keeping zero `未比对`.
 */
export function buildRetroactiveHintUrl(
  code: string,
  atSeq: number,
  room: Pick<Envelope, 'botBudget' | 'botCompute' | 'engine'> | null | undefined,
  mode: CoachMode,
  coachBudgetMode: CoachBudgetMode = 'room',
  meta?: RuntimeHealthMetadata | null,
  forceLow = false,
): string {
  const params = new URLSearchParams();
  const compute = isGpuLocked(meta) || room?.botCompute === 'cpu' ? 'cpu' : 'gpu';
  let budget: string;
  if (forceLow) {
    budget = 'low';
  } else if (mode === 'winrate') {
    budget = coachBudgetMode === 'room' ? 'low' : coachBudgetMode;
  } else {
    budget = coachBudgetMode === 'room' ? (room?.botBudget || 'low') : coachBudgetMode;
  }
  // On pure CPU, cap `max`/`ultra` retroactive backfills at `high` to avoid multi-second stalls.
  if (compute === 'cpu' && (budget === 'max' || budget === 'ultra')) {
    budget = 'high';
  }
  params.set('atSeq', String(Math.max(0, Math.trunc(atSeq))));
  params.set('budget', budget);
  params.set('compute', compute);
  return `/api/rooms/${encodeURIComponent(code)}/hint?${params.toString()}`;
}

/**
 * Matches a recommendation entry to its `18796` `hintMeta.candidates` telemetry
 * (`pyKey`, `priorProbPct`, `evalProbPct`, `scoreKind`, `searched`, `searchQ`, `searchWinPct`).
 */
export function matchCandidateMeta(
  hint: TrainingHint | null | undefined,
  rec: HintRecommendation | null | undefined,
  idx: number,
): CandidateMetaView | null {
  const list = hint?.hintMeta?.candidates;
  if (!list?.length || !rec) return null;

  const cmd = (rec.command || {}) as Record<string, unknown>;
  const choice = typeof cmd.choice === 'string' ? cmd.choice : '';
  const pyoptIdx = choice.startsWith('pyopt:') ? Number(choice.slice(6)) : NaN;
  const recPyKey = typeof rec.pyKey === 'string' && rec.pyKey ? rec.pyKey : null;

  const matched =
    (recPyKey ? list.find((c) => c.pyKey === recPyKey) : undefined) ??
    (Number.isInteger(pyoptIdx) ? list.find((c) => c.optionIndex === pyoptIdx) : undefined) ??
    list.find((c) => c.rank === idx + 1) ??
    list.find((c) => c.label && c.label === rec.label) ??
    list[idx];

  if (!matched) return null;
  return {
    pyKey: typeof matched.pyKey === 'string' ? matched.pyKey : recPyKey,
    priorProbPct: finiteNum(matched.priorProbPct),
    evalProbPct: finiteNum(matched.evalProbPct),
    scoreKind: typeof matched.scoreKind === 'string' ? matched.scoreKind : (typeof rec.scoreKind === 'string' ? rec.scoreKind : null),
    searched: !!matched.searched,
    searchQ: finiteNum(matched.searchQ),
    searchWinPct: finiteNum(matched.searchWinPct),
  };
}

/**
 * Maps move-match grade + winrate delta (%) into spoiler-free evaluation quality tier:
 * - `moveGrade === 'top1'` -> `'top1'` (最佳 / 一选)
 * - else if delta present: `>= +1.5` -> `'good'`, `>= -1.5` -> `'steady'`, `>= -4.5` -> `'inaccurate'`, `< -4.5` -> `'blunder'`
 * - else fallback to `moveGrade` (`'good'`, `'unknown'` — never false negative!).
 */
export function classifyWinrateMove(
  moveGrade: CoachFeedbackGrade | 'unknown' | null | undefined,
  delta: number | null | undefined,
): WinrateMoveGrade {
  if (moveGrade === 'top1') return 'top1';
  if (typeof delta === 'number' && Number.isFinite(delta)) {
    if (delta >= 1.5) return 'good';
    if (delta >= -1.5) return 'steady';
    if (delta >= -4.5) return 'inaccurate';
    return 'blunder';
  }
  if (moveGrade === 'good') return 'good';
  if (moveGrade === 'diverge') return 'inaccurate';
  return 'unknown';
}

/**
 * Computes current tempo stage, 100-score differential (never double minus!),
 * and distance to next break for the live evaluation bar and Coach panel.
 */
export function computeTempoDiagnosis(state: State | null | undefined, you: number): TempoDiagnosis | null {
  if (!state || !state.players?.length) return null;
  const seatIdx = you >= 0 && you < state.players.length ? you : 0;
  const me = state.players[seatIdx];
  const myScore = Number.isFinite(me.score) ? me.score : liveScore(me.appeal, me.conservation);

  const others = state.players.filter((_, i) => i !== seatIdx);
  const bestOppScore = others.length
    ? Math.max(...others.map((o) => (Number.isFinite(o.score) ? o.score : liveScore(o.appeal, o.conservation))))
    : myScore;

  const scoreDiff = myScore - bestOppScore;
  const absDiff = Math.abs(scoreDiff);
  const statusLabel: '领先' | '落后' | '均势' =
    scoreDiff > 0 ? '领先' : scoreDiff < 0 ? '落后' : '均势';
  const diffText =
    scoreDiff > 0
      ? `领先 +${absDiff} 分`
      : scoreDiff < 0
        ? `落后 ${absDiff} 分`
        : '均势 0 分';

  const maxCons = Math.max(...state.players.map((pl) => pl.conservation || 0));
  const maxAppeal = Math.max(...state.players.map((pl) => pl.appeal || 0));
  let stage: TempoStage;
  if (state.phase === 'ended' || state.finalTriggered) {
    stage = '终局收官';
  } else if (maxCons >= 18 || maxAppeal >= 65 || state.round >= 4) {
    stage = '保护冲刺';
  } else if (state.turn >= 5 || state.round >= 2 || maxAppeal >= 25 || maxCons >= 5) {
    stage = '中盘提速';
  } else {
    stage = '开局构筑';
  }

  const breakLimit = Math.max(0, state.breakLimit || 0);
  const breakProgress = Math.max(0, state.break || 0);
  const breakLeft = Math.max(0, breakLimit - breakProgress);

  return {
    stage,
    myScore,
    bestOppScore,
    scoreDiff,
    absDiff,
    statusLabel,
    diffText,
    breakLeft,
    breakProgress,
    breakLimit,
  };
}

/**
 * Finds the post-game analysis entry corresponding to a replay snapshot `seq`.
 * Note: jumping to a decision shows `Math.max(0, entry.seq - 1)`, so check both `seq + 1` and `seq`.
 */
export function findReplayAnalysisEntry(
  analysis: TrainingAnalysis | null | undefined,
  seq: number,
): AnalysisEntry | null {
  if (!analysis?.entries?.length) return null;
  const exact = analysis.entries.find((e) => e.seq === seq);
  if (exact) return exact;
  const preTurn = analysis.entries.find((e) => e.seq === seq + 1);
  if (preTurn) return preTurn;
  return null;
}

function keyMomentToTurningPoint(m: AnalysisKeyMoment, index: number): TurningPointItem {
  return {
    key: `km:${m.seq}:${index}`,
    seq: m.seq,
    turn: m.turn,
    kindLabel: m.kindLabel || (m.kind === 'mistake' ? '失误' : m.kind === 'brilliant' ? '高光' : '转折'),
    qualityLabel: m.qualityLabel || m.kindLabel || '',
    winBefore: Number.isFinite(m.winBefore) ? m.winBefore : null,
    winAfter: Number.isFinite(m.winAfter) ? m.winAfter : null,
    winDelta: Number.isFinite(m.winDelta) ? m.winDelta : null,
    chosen: m.chosen || '',
    suggested: m.suggested || '',
    takeaway: m.takeaway || '',
  };
}

/**
 * Extracts ordered key turning points for the step-by-step review navigator.
 */
export function getTurningPoints(analysis: TrainingAnalysis | null | undefined): TurningPointItem[] {
  if (!analysis) return [];
  const seen = new Set<number>();
  const result: TurningPointItem[] = [];

  if (analysis.keyMoments?.length) {
    const sorted = [...analysis.keyMoments].sort((a, b) => a.seq - b.seq);
    sorted.forEach((m, idx) => {
      if (seen.has(m.seq)) return;
      seen.add(m.seq);
      result.push(keyMomentToTurningPoint(m, idx));
    });
    return result;
  }

  for (const e of analysis.entries || []) {
    const notable =
      /恶手|疑问手|缓手|mistake|blunder|inaccuracy/i.test(e.rating || '') ||
      (e.winDelta !== undefined && Math.abs(e.winDelta) >= 5);
    if (!notable || seen.has(e.seq)) continue;
    seen.add(e.seq);
    result.push({
      key: `en:${e.seq}`,
      seq: e.seq,
      turn: e.turn,
      kindLabel: e.rating || '关键步',
      qualityLabel: e.rating || '',
      winBefore: e.winBefore ?? null,
      winAfter: e.winAfter ?? null,
      winDelta: e.winDelta ?? null,
      chosen: e.chosen || '',
      suggested: e.suggested || '',
      takeaway: (e.reasons || []).join('；'),
    });
  }

  return result;
}
