import { writable, type Readable } from 'svelte/store';
import type { HintMeta, HintVObs, TrainingAnalysis, TrainingHint } from './types';

export type CoachMode = 'winrate' | 'coach' | 'ondemand' | 'exam';
export type CoachBudgetMode = 'room' | 'low' | 'medium' | 'high' | 'max' | 'ultra';
export type CoachFeedbackGrade = 'top1' | 'good' | 'diverge';
export type WinrateMoveGrade = 'top1' | 'good' | 'steady' | 'inaccurate' | 'blunder' | 'unknown';

export interface CoachFeedback {
  seq: number;
  grade: CoachFeedbackGrade;
  chosenSummary: string;
  topSummary: string;
  scoreGap?: number;
  canUndoSeq: number;
}

export interface SilentPreHint {
  seq: number;
  winrate: number | null;
  expectedRank: number | null;
  hint: TrainingHint;
}

export interface WinrateHistoryEntry {
  seq: number;
  turnLabel: string;
  moveSummary: string;
  prevWinrate: number | null;
  nextWinrate: number;
  delta: number | null;
  grade: WinrateMoveGrade;
  topLabel?: string;
  revealed?: boolean;
  coachMode?: CoachMode;
  /** Full finalized sequence evaluation attached to irreversible checkpoint nodes. */
  sequenceEval?: CompletedSequenceEval;
}

export interface LastWinrateDelta {
  seq: number;
  moveSummary: string;
  prevWinrate: number | null;
  nextWinrate: number;
  delta: number | null;
  grade: WinrateMoveGrade;
  topLabel?: string;
  canUndoSeq: number;
  showTopAlternative: boolean;
}

export interface SequenceStepRecord {
  seqBefore: number;
  seqAfter: number;
  moveSummary: string;
  grade: CoachFeedbackGrade | 'unknown';
  agreementScore: number | null;
  chosenProbPct: number | null;
  top1ProbPct: number | null;
  top1Label: string | null;
  preWinrate: number | null;
  postWinrate: number | null;
  stepDelta: number | null;
  matchedBy?: 'authoritative' | 'fallback' | 'outside_topk' | 'unmatched';
  outsideTopK?: boolean;
  evalMode?: 'search' | 'prior';
  searchWinPct?: number | null;
  searchTop1WinPct?: number | null;
  searchQGap?: number | null;
  preHeadSource?: string | null;
  postHeadSource?: string | null;
}

export interface ActiveSequence {
  anchorSeq: number;
  anchorWinrate: number | null;
  anchorExpectedRank: number | null;
  anchorHeadSource?: string | null;
  steps: SequenceStepRecord[];
}

export interface CompletedSequenceEval {
  anchorSeq: number;
  endSeq: number;
  stepCount: number;
  triggerReason: string;
  startWinrate: number | null;
  endWinrate: number | null;
  totalDelta: number | null;
  startExpectedRank: number | null;
  endExpectedRank: number | null;
  agreementPct: number | null;
  top1Count: number;
  evaluatedStepCount: number;
  unmatchedStepCount?: number;
  overallGrade: WinrateMoveGrade;
  steps: SequenceStepRecord[];
  showDetails: boolean;
  coachMode?: CoachMode;
  valuationComparable?: boolean;
  headNote?: string | null;
}

export interface AiCoachSnapshot {
  coachMode: CoachMode;
  coachBudgetMode: CoachBudgetMode;
  showAiBadges: boolean;
  liveHint: TrainingHint | null;
  lastVObs: HintVObs | null;
  lastHintMeta: HintMeta | null;
  hintLoading: boolean;
  hintError: string | null;
  lastCoachFeedback: CoachFeedback | null;
  silentPreHint: SilentPreHint | null;
  winrateHistory: WinrateHistoryEntry[];
  selectedHistorySeq: number | null;
  lastWinrateDelta: LastWinrateDelta | null;
  activeSequence: ActiveSequence | null;
  lastSequenceEval: CompletedSequenceEval | null;
  sequenceSettling: boolean;
  postGameAnalysis: TrainingAnalysis | null;
  analysisLoading: boolean;
  analysisError: string | null;
  activeReviewSeq: number | null;
  examRoomCode: string | null;
  examCleanFromStart: boolean;
  examEverAssisted: boolean;
  examCompromised: boolean;
  examCompromiseReason: string | null;
  exerciseShowHints: boolean;
  completedExercises: string[];
}

export const AI_COACH_MODE_KEY = 'arknova-ai-coach-mode';
export const AI_COACH_BUDGET_KEY = 'arknova-ai-coach-budget';
export const AI_BADGES_KEY = 'arknova-ai-badges';
export const AI_EXERCISE_PROGRESS_KEY = 'arknova-ai-exercise-progress';
const AI_ROOM_HISTORY_PREFIX = 'arknova-ai-room-history-v1:';
const AI_ROOM_HISTORY_INDEX_KEY = 'arknova-ai-room-history-index-v1';
const MAX_PERSISTED_ROOMS = 12;

const MAX_WINRATE_HISTORY = 120;

interface PersistedRoomCoachState {
  winrateHistory: WinrateHistoryEntry[];
  lastSequenceEval: CompletedSequenceEval | null;
  examRoomCode: string | null;
  examCleanFromStart?: boolean;
  examEverAssisted?: boolean;
  examCompromised: boolean;
  examCompromiseReason: string | null;
  updatedAt: number;
}

function safeStorageParseRoom(raw: string | null): Partial<PersistedRoomCoachState> | null {
  if (!raw) return null;
  try {
    const parsed = JSON.parse(raw);
    return parsed && typeof parsed === 'object' ? (parsed as Partial<PersistedRoomCoachState>) : null;
  } catch {
    return null;
  }
}

function mergePersistedRoomStates(
  a: Partial<PersistedRoomCoachState> | null,
  b: Partial<PersistedRoomCoachState> | null,
): Partial<PersistedRoomCoachState> | null {
  if (!a) return b;
  if (!b) return a;
  const aUpdated = typeof a.updatedAt === 'number' && Number.isFinite(a.updatedAt) ? a.updatedAt : 0;
  const bUpdated = typeof b.updatedAt === 'number' && Number.isFinite(b.updatedAt) ? b.updatedAt : 0;
  const primary = bUpdated > aUpdated ? b : a;
  const secondary = primary === b ? a : b;

  const primaryCode = typeof primary.examRoomCode === 'string' ? primary.examRoomCode : null;
  const secondaryCode = typeof secondary.examRoomCode === 'string' ? secondary.examRoomCode : null;
  const examRoomCode = primaryCode || secondaryCode;
  const sameRoom = !!examRoomCode && primaryCode === examRoomCode && secondaryCode === examRoomCode;

  // RT-78: Monotonic logical-OR merge across sessionStorage & localStorage so a stale tab
  // can NEVER overwrite a compromised/assisted exam record back to clean.
  let examEverAssisted: boolean;
  let examCompromised: boolean;
  let examCleanFromStart: boolean;
  let examCompromiseReason: string | null;

  if (sameRoom) {
    examEverAssisted = !!a.examEverAssisted || !!b.examEverAssisted;
    examCompromised = !!a.examCompromised || !!b.examCompromised;
    examCleanFromStart =
      a.examCleanFromStart === true &&
      b.examCleanFromStart === true &&
      !examEverAssisted &&
      !examCompromised;
    examCompromiseReason =
      (a.examCompromised ? a.examCompromiseReason : null) ||
      (b.examCompromised ? b.examCompromiseReason : null) ||
      a.examCompromiseReason ||
      b.examCompromiseReason ||
      null;
  } else {
    const src = primaryCode === examRoomCode ? primary : secondary;
    examEverAssisted = !!src.examEverAssisted;
    examCompromised = !!src.examCompromised;
    examCleanFromStart = src.examCleanFromStart === true && !examEverAssisted && !examCompromised;
    examCompromiseReason = src.examCompromiseReason ?? null;
  }

  return {
    winrateHistory: Array.isArray(primary.winrateHistory)
      ? primary.winrateHistory
      : Array.isArray(secondary.winrateHistory)
        ? secondary.winrateHistory
        : [],
    lastSequenceEval: primary.lastSequenceEval ?? secondary.lastSequenceEval ?? null,
    examRoomCode,
    examCleanFromStart,
    examEverAssisted,
    examCompromised,
    examCompromiseReason,
    updatedAt: Math.max(aUpdated, bUpdated),
  };
}

function readMergedPersistedRoomState(key: string): Partial<PersistedRoomCoachState> | null {
  if (typeof window === 'undefined') return null;
  let sessRaw: string | null = null;
  let locRaw: string | null = null;
  try {
    sessRaw = window.sessionStorage.getItem(key);
  } catch {
    /* ignore */
  }
  try {
    locRaw = window.localStorage.getItem(key);
  } catch {
    /* ignore */
  }
  const sess = safeStorageParseRoom(sessRaw);
  const loc = safeStorageParseRoom(locRaw);
  const merged = mergePersistedRoomStates(sess, loc);
  if (
    merged &&
    (merged.examCompromised || merged.examEverAssisted) &&
    (!sess || !sess.examCompromised !== !merged.examCompromised || !sess.examEverAssisted !== !merged.examEverAssisted)
  ) {
    try {
      window.sessionStorage.setItem(key, JSON.stringify(merged));
    } catch {
      /* ignore */
    }
  }
  return merged;
}

function writeSessionOnly(key: string, value: string): void {
  if (typeof window === 'undefined') return;
  try {
    window.sessionStorage.setItem(key, value);
  } catch {
    /* ignore */
  }
}

function safeSessionGet(key: string): string | null {
  if (typeof window === 'undefined') return null;
  try {
    return window.localStorage.getItem(key) ?? window.sessionStorage.getItem(key);
  } catch {
    try {
      return window.sessionStorage.getItem(key);
    } catch {
      return null;
    }
  }
}

function safeSessionSet(key: string, value: string): void {
  if (typeof window === 'undefined') return;
  try {
    window.sessionStorage.setItem(key, value);
  } catch {
    /* ignore */
  }
  try {
    window.localStorage.setItem(key, value);
  } catch {
    /* ignore */
  }
}

function safeSessionRemove(key: string): void {
  if (typeof window === 'undefined') return;
  try {
    window.sessionStorage.removeItem(key);
  } catch {
    /* ignore */
  }
  try {
    window.localStorage.removeItem(key);
  } catch {
    /* ignore */
  }
}

function safeGet(key: string): string | null {
  if (typeof window === 'undefined') return null;
  try {
    return window.localStorage.getItem(key);
  } catch {
    return null;
  }
}

function safeSet(key: string, value: string): void {
  if (typeof window === 'undefined') return;
  try {
    window.localStorage.setItem(key, value);
  } catch {
    /* Ignore storage quota or private-mode errors. */
  }
}

export function isCoachMode(value: unknown): value is CoachMode {
  return value === 'winrate' || value === 'coach' || value === 'ondemand' || value === 'exam';
}

export function isCoachBudgetMode(value: unknown): value is CoachBudgetMode {
  return (
    value === 'room' ||
    value === 'low' ||
    value === 'medium' ||
    value === 'high' ||
    value === 'max' ||
    value === 'ultra'
  );
}

function readCoachMode(): CoachMode {
  const raw = safeGet(AI_COACH_MODE_KEY);
  return isCoachMode(raw) ? raw : 'winrate';
}

function readCoachBudgetMode(): CoachBudgetMode {
  const raw = safeGet(AI_COACH_BUDGET_KEY);
  return isCoachBudgetMode(raw) ? raw : 'room';
}

function readShowAiBadges(): boolean {
  const raw = safeGet(AI_BADGES_KEY);
  if (raw === null) return true;
  const v = raw.trim().toLowerCase();
  return v !== '0' && v !== 'off' && v !== 'false';
}

function readCompletedExercises(): string[] {
  const raw = safeGet(AI_EXERCISE_PROGRESS_KEY);
  if (!raw) return [];
  try {
    const parsed: unknown = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    const seen = new Set<string>();
    const out: string[] = [];
    for (const item of parsed) {
      if (typeof item !== 'string') continue;
      const id = item.trim();
      if (!id || seen.has(id)) continue;
      seen.add(id);
      out.push(id);
    }
    return out;
  } catch {
    return [];
  }
}

/**
 * Svelte 5 `$state` source of truth for runes-mode components (`AiCoachPanel`,
 * `AiEvalBar`, `AiReplayCoachStrip`, `AiTrainingPresets`).
 */
export const aiCoachState = $state<AiCoachSnapshot>({
  coachMode: readCoachMode(),
  coachBudgetMode: readCoachBudgetMode(),
  showAiBadges: readShowAiBadges(),
  liveHint: null,
  lastVObs: null,
  lastHintMeta: null,
  hintLoading: false,
  hintError: null,
  lastCoachFeedback: null,
  silentPreHint: null,
  winrateHistory: [],
  selectedHistorySeq: null,
  lastWinrateDelta: null,
  activeSequence: null,
  lastSequenceEval: null,
  sequenceSettling: false,
  postGameAnalysis: null,
  analysisLoading: false,
  analysisError: null,
  activeReviewSeq: null,
  examRoomCode: null,
  examCleanFromStart: false,
  examEverAssisted: false,
  examCompromised: false,
  examCompromiseReason: null,
  exerciseShowHints: true,
  completedExercises: readCompletedExercises(),
});

function cloneSnapshot(): AiCoachSnapshot {
  return {
    coachMode: aiCoachState.coachMode,
    coachBudgetMode: aiCoachState.coachBudgetMode,
    showAiBadges: aiCoachState.showAiBadges,
    liveHint: aiCoachState.liveHint,
    lastVObs: aiCoachState.lastVObs,
    lastHintMeta: aiCoachState.lastHintMeta,
    hintLoading: aiCoachState.hintLoading,
    hintError: aiCoachState.hintError,
    lastCoachFeedback: aiCoachState.lastCoachFeedback,
    silentPreHint: aiCoachState.silentPreHint,
    winrateHistory: aiCoachState.winrateHistory,
    selectedHistorySeq: aiCoachState.selectedHistorySeq,
    lastWinrateDelta: aiCoachState.lastWinrateDelta,
    activeSequence: aiCoachState.activeSequence,
    lastSequenceEval: aiCoachState.lastSequenceEval,
    sequenceSettling: aiCoachState.sequenceSettling,
    postGameAnalysis: aiCoachState.postGameAnalysis,
    analysisLoading: aiCoachState.analysisLoading,
    analysisError: aiCoachState.analysisError,
    activeReviewSeq: aiCoachState.activeReviewSeq,
    examRoomCode: aiCoachState.examRoomCode,
    examCleanFromStart: aiCoachState.examCleanFromStart,
    examEverAssisted: aiCoachState.examEverAssisted,
    examCompromised: aiCoachState.examCompromised,
    examCompromiseReason: aiCoachState.examCompromiseReason,
    exerciseShowHints: aiCoachState.exerciseShowHints,
    completedExercises: aiCoachState.completedExercises,
  };
}

const mirrorStore = writable<AiCoachSnapshot>(cloneSnapshot());

/**
 * Synchronized Svelte Readable store (`$aiCoach.xxx`) so legacy-mode `.svelte`
 * components (`GameTable.svelte`, `TrainingAssist.svelte`, `MatchLobby.svelte`,
 * `exercises/+page.svelte`) also react instantaneously alongside runes components.
 */
export const aiCoach: Readable<AiCoachSnapshot> = {
  subscribe: mirrorStore.subscribe,
};

function publish(): void {
  mirrorStore.set(cloneSnapshot());
}

export function getCoachSnapshot(): AiCoachSnapshot {
  return cloneSnapshot();
}

export function setCoachMode(mode: CoachMode): void {
  if (!isCoachMode(mode)) return;
  const changed = aiCoachState.coachMode !== mode;
  aiCoachState.coachMode = mode;
  if (changed) {
    abortSharedHintRequests();
    aiCoachState.liveHint = null;
    aiCoachState.lastHintMeta = null;
    aiCoachState.silentPreHint = null;
    aiCoachState.hintError = null;
  }
  safeSet(AI_COACH_MODE_KEY, mode);
  publish();
}

export function setCoachBudgetMode(mode: CoachBudgetMode): void {
  if (!isCoachBudgetMode(mode)) return;
  aiCoachState.coachBudgetMode = mode;
  safeSet(AI_COACH_BUDGET_KEY, mode);
  publish();
}

export function setShowAiBadges(show: boolean): void {
  aiCoachState.showAiBadges = !!show;
  safeSet(AI_BADGES_KEY, aiCoachState.showAiBadges ? '1' : '0');
  publish();
}

export function toggleShowAiBadges(): void {
  setShowAiBadges(!aiCoachState.showAiBadges);
}

export function setLiveHint(hint: TrainingHint | null): void {
  aiCoachState.liveHint = hint;
  if (hint?.hintMeta) {
    aiCoachState.lastHintMeta = hint.hintMeta;
    if (hint.hintMeta.vObs) {
      aiCoachState.lastVObs = hint.hintMeta.vObs;
    }
  }
  publish();
}

export function setLastVObs(vObs: HintVObs | null): void {
  aiCoachState.lastVObs = vObs;
  publish();
}

export function setLastHintMeta(meta: HintMeta | null): void {
  aiCoachState.lastHintMeta = meta;
  if (meta?.vObs) {
    aiCoachState.lastVObs = meta.vObs;
  }
  publish();
}

export function setHintLoading(loading: boolean): void {
  aiCoachState.hintLoading = !!loading;
  publish();
}

export function setHintError(error: string | null): void {
  aiCoachState.hintError = error;
  publish();
}

export function setLastCoachFeedback(feedback: CoachFeedback | null): void {
  aiCoachState.lastCoachFeedback = feedback;
  publish();
}

export function setSilentPreHint(snap: SilentPreHint | null): void {
  aiCoachState.silentPreHint = snap;
  if (snap?.hint?.hintMeta) {
    aiCoachState.lastHintMeta = snap.hint.hintMeta;
    if (snap.hint.hintMeta.vObs) {
      aiCoachState.lastVObs = snap.hint.hintMeta.vObs;
    }
  }
  publish();
}

export function pushWinrateHistory(entry: WinrateHistoryEntry): void {
  const filtered = aiCoachState.winrateHistory.filter((item) => item.seq !== entry.seq);
  const next = [...filtered, entry]
    .sort((a, b) => a.seq - b.seq)
    .slice(-MAX_WINRATE_HISTORY);
  aiCoachState.winrateHistory = next;
  if (
    aiCoachState.selectedHistorySeq !== null &&
    !next.some((item) => item.seq === aiCoachState.selectedHistorySeq)
  ) {
    aiCoachState.selectedHistorySeq = null;
  }
  publish();
}

export function setSelectedHistorySeq(seq: number | null): void {
  if (seq !== null && !aiCoachState.winrateHistory.some((item) => item.seq === seq)) {
    aiCoachState.selectedHistorySeq = null;
  } else {
    aiCoachState.selectedHistorySeq = seq;
  }
  publish();
}

export function toggleSelectedHistorySeq(seq: number): void {
  if (aiCoachState.selectedHistorySeq === seq) {
    setSelectedHistorySeq(null);
  } else {
    setSelectedHistorySeq(seq);
  }
}

export function pruneWinrateHistoryAfter(maxSeq: number): void {
  const nextHistory = aiCoachState.winrateHistory.filter((item) => item.seq <= maxSeq);
  aiCoachState.winrateHistory = nextHistory;
  if (aiCoachState.selectedHistorySeq !== null && aiCoachState.selectedHistorySeq > maxSeq) {
    aiCoachState.selectedHistorySeq = null;
  }
  if (aiCoachState.lastWinrateDelta && aiCoachState.lastWinrateDelta.seq > maxSeq) {
    aiCoachState.lastWinrateDelta = null;
  }
  if (aiCoachState.silentPreHint && aiCoachState.silentPreHint.seq > maxSeq) {
    aiCoachState.silentPreHint = null;
  }
  publish();
}

/**
 * Removes any tentative/undoable `winrateHistory`, `lastWinrateDelta`, and `lastSequenceEval`
 * entries whose sequence numbers match steps reverted by `undo` (Go monotonically increments
 * `room.seq` on undo, so pruning by `seq <= nextRoom.seq` cannot clear undone ghost points).
 */
export function rollbackUndoableWinrateEntries(undoneSeqs: number[]): void {
  const target = new Set(undoneSeqs.filter((n) => typeof n === 'number' && Number.isFinite(n)));
  if (target.size === 0) return;
  let changed = false;

  const nextHistory = aiCoachState.winrateHistory.filter((item) => {
    const hitSelf = target.has(item.seq);
    const hitStep = !!item.sequenceEval?.steps?.some((st) => target.has(st.seqAfter));
    return !hitSelf && !hitStep;
  });
  if (nextHistory.length !== aiCoachState.winrateHistory.length) {
    aiCoachState.winrateHistory = nextHistory;
    changed = true;
  }
  if (
    aiCoachState.selectedHistorySeq !== null &&
    !aiCoachState.winrateHistory.some((item) => item.seq === aiCoachState.selectedHistorySeq)
  ) {
    aiCoachState.selectedHistorySeq = null;
    changed = true;
  }
  if (aiCoachState.lastWinrateDelta && target.has(aiCoachState.lastWinrateDelta.seq)) {
    aiCoachState.lastWinrateDelta = null;
    changed = true;
  }
  if (
    aiCoachState.lastSequenceEval &&
    (target.has(aiCoachState.lastSequenceEval.endSeq) ||
      aiCoachState.lastSequenceEval.steps.some((st) => target.has(st.seqAfter)))
  ) {
    const latestRemaining = [...aiCoachState.winrateHistory]
      .reverse()
      .find((item) => item.sequenceEval)?.sequenceEval;
    aiCoachState.lastSequenceEval = latestRemaining ? { ...latestRemaining, showDetails: false } : null;
    changed = true;
  }
  if (aiCoachState.silentPreHint && target.has(aiCoachState.silentPreHint.seq)) {
    aiCoachState.silentPreHint = null;
    changed = true;
  }
  evictSilentHintsForSeqs(target);
  if (changed) {
    publish();
  }
}

export function setLastWinrateDelta(delta: LastWinrateDelta | null): void {
  aiCoachState.lastWinrateDelta = delta;
  publish();
}

export function toggleRevealLastAlternative(): void {
  const current = aiCoachState.lastWinrateDelta;
  if (!current) return;
  const nextShow = !current.showTopAlternative;
  aiCoachState.lastWinrateDelta = { ...current, showTopAlternative: nextShow };
  if (nextShow) {
    aiCoachState.winrateHistory = aiCoachState.winrateHistory.map((item) =>
      item.seq === current.seq ? { ...item, revealed: true } : item,
    );
  }
  publish();
}

export function clearWinrateState(): void {
  aiCoachState.silentPreHint = null;
  aiCoachState.winrateHistory = [];
  aiCoachState.selectedHistorySeq = null;
  aiCoachState.lastWinrateDelta = null;
  publish();
}

export function startActiveSequence(
  anchorSeq: number,
  anchorWinrate: number | null,
  anchorExpectedRank: number | null = null,
  anchorHeadSource: string | null = null,
): void {
  aiCoachState.activeSequence = {
    anchorSeq,
    anchorWinrate,
    anchorExpectedRank,
    anchorHeadSource,
    steps: [],
  };
  publish();
}

export function appendSequenceStep(step: SequenceStepRecord): void {
  const current = aiCoachState.activeSequence;
  if (!current) {
    aiCoachState.activeSequence = {
      anchorSeq: step.seqBefore,
      anchorWinrate: step.preWinrate,
      anchorExpectedRank: null,
      steps: [step],
    };
  } else {
    const filtered = current.steps.filter((s) => s.seqAfter !== step.seqAfter);
    aiCoachState.activeSequence = {
      ...current,
      anchorWinrate: current.anchorWinrate ?? step.preWinrate,
      steps: [...filtered, step].sort((a, b) => a.seqAfter - b.seqAfter),
    };
  }
  publish();
}

export function updateSequenceStepPostWinrate(seqAfter: number, postWinrate: number | null): void {
  const current = aiCoachState.activeSequence;
  if (!current) return;
  let changed = false;
  const nextSteps = current.steps.map((step) => {
    if (step.seqAfter !== seqAfter) return step;
    changed = true;
    const stepDelta =
      postWinrate !== null && step.preWinrate !== null
        ? Number((postWinrate - step.preWinrate).toFixed(1))
        : null;
    return { ...step, postWinrate, stepDelta };
  });
  if (!changed) return;
  aiCoachState.activeSequence = { ...current, steps: nextSteps };
  publish();
}

export function updateSequenceStepRecord(seqAfter: number, updated: SequenceStepRecord): void {
  const current = aiCoachState.activeSequence;
  if (!current) return;
  let changed = false;
  const nextSteps = current.steps.map((step) => {
    if (step.seqAfter !== seqAfter) return step;
    changed = true;
    return updated;
  });
  if (!changed) return;
  aiCoachState.activeSequence = {
    ...current,
    anchorWinrate: current.anchorWinrate ?? updated.preWinrate,
    steps: nextSteps,
  };
  publish();
}

export function pruneActiveSequenceAfter(maxSeq: number): void {
  const current = aiCoachState.activeSequence;
  if (current) {
    if (current.anchorSeq > maxSeq) {
      aiCoachState.activeSequence = null;
    } else {
      const nextSteps = current.steps.filter((s) => s.seqBefore < maxSeq);
      aiCoachState.activeSequence = { ...current, steps: nextSteps };
    }
  }
  if (aiCoachState.lastSequenceEval && aiCoachState.lastSequenceEval.endSeq > maxSeq) {
    aiCoachState.lastSequenceEval = null;
  }
  publish();
}

/**
 * Pops the last step from `activeSequence.steps` on `undo` (`mode: 'step'`).
 * Go monotonically increments `room.seq` on undo, so pruning by `seqBefore >= nextRoom.seq`
 * misses undone steps; popping directly removes the exact reverted step.
 */
export function popActiveSequenceStep(newAnchorSeq?: number): void {
  const current = aiCoachState.activeSequence;
  if (!current) {
    if (newAnchorSeq !== undefined) {
      aiCoachState.activeSequence = {
        anchorSeq: newAnchorSeq,
        anchorWinrate: null,
        anchorExpectedRank: null,
        steps: [],
      };
      publish();
    }
    return;
  }
  const nextSteps = current.steps.slice(0, -1);
  if (nextSteps.length === 0) {
    aiCoachState.activeSequence = {
      anchorSeq: newAnchorSeq ?? current.anchorSeq,
      anchorWinrate: current.anchorWinrate,
      anchorExpectedRank: current.anchorExpectedRank,
      steps: [],
    };
  } else {
    aiCoachState.activeSequence = { ...current, steps: nextSteps };
  }
  publish();
}

/**
 * Clears all steps in the current reversible chain on `undo` (`mode: 'turn'` / `'venom-restart'`)
 * and re-anchors cleanly at `anchorSeq`.
 */
export function resetActiveSequence(
  anchorSeq: number,
  anchorWinrate?: number | null,
  anchorExpectedRank?: number | null,
  anchorHeadSource?: string | null,
): void {
  const prev = aiCoachState.activeSequence;
  aiCoachState.activeSequence = {
    anchorSeq,
    anchorWinrate: anchorWinrate !== undefined ? anchorWinrate : (prev?.anchorWinrate ?? null),
    anchorExpectedRank: anchorExpectedRank !== undefined ? anchorExpectedRank : (prev?.anchorExpectedRank ?? null),
    anchorHeadSource: anchorHeadSource !== undefined ? anchorHeadSource : (prev?.anchorHeadSource ?? null),
    steps: [],
  };
  publish();
}

export function setLastSequenceEval(evalResult: CompletedSequenceEval | null): void {
  aiCoachState.lastSequenceEval = evalResult;
  publish();
}

export function toggleSequenceDetails(): void {
  const current = aiCoachState.lastSequenceEval;
  if (!current) return;
  aiCoachState.lastSequenceEval = { ...current, showDetails: !current.showDetails };
  publish();
}

export function setSequenceSettling(val: boolean): void {
  aiCoachState.sequenceSettling = !!val;
  publish();
}

export function clearSequenceState(): void {
  aiCoachState.activeSequence = null;
  aiCoachState.lastSequenceEval = null;
  aiCoachState.sequenceSettling = false;
  publish();
}

/**
 * Resets transient coach/eval state and prunes any winrateHistory checkpoints strictly
 * after `targetSeq` following a Force Undo (either local or approved remotely).
 */
export function pruneCoachHistoryAfterForceUndo(
  targetSeq: number,
  code?: string,
  seat = -1,
): void {
  abortSharedHintRequests();
  const safeTarget = Number.isFinite(targetSeq) ? Math.max(0, Math.trunc(targetSeq)) : 0;
  aiCoachState.winrateHistory = aiCoachState.winrateHistory.filter((item) => item.seq <= safeTarget);
  if (aiCoachState.selectedHistorySeq !== null && aiCoachState.selectedHistorySeq > safeTarget) {
    aiCoachState.selectedHistorySeq = null;
  }
  aiCoachState.liveHint = null;
  aiCoachState.silentPreHint = null;
  aiCoachState.lastWinrateDelta = null;
  aiCoachState.lastCoachFeedback = null;
  aiCoachState.activeSequence = null;
  aiCoachState.sequenceSettling = false;
  aiCoachState.postGameAnalysis = null;
  aiCoachState.activeReviewSeq = null;
  const latestRemaining = [...aiCoachState.winrateHistory]
    .reverse()
    .find((item) => item.sequenceEval)?.sequenceEval;
  aiCoachState.lastSequenceEval = latestRemaining ? { ...latestRemaining, showDetails: false } : null;
  publish();
  if (code && seat >= 0) {
    persistRoomCoachHistory(code, seat);
  }
}

export function setPostGameAnalysis(analysis: TrainingAnalysis | null): void {
  aiCoachState.postGameAnalysis = analysis;
  publish();
}

export function setActiveReviewSeq(seq: number | null): void {
  aiCoachState.activeReviewSeq = seq;
  publish();
}

export function setExerciseShowHints(show: boolean): void {
  aiCoachState.exerciseShowHints = !!show;
  publish();
}

export function toggleExerciseShowHints(): void {
  setExerciseShowHints(!aiCoachState.exerciseShowHints);
}

export function markExerciseCompleted(id: string): void {
  const clean = String(id || '').trim();
  if (!clean || aiCoachState.completedExercises.includes(clean)) return;
  const next = [...aiCoachState.completedExercises, clean];
  aiCoachState.completedExercises = next;
  safeSet(AI_EXERCISE_PROGRESS_KEY, JSON.stringify(next));
  publish();
}

function roomHistoryStorageKey(code: string, seat: number): string {
  return `${AI_ROOM_HISTORY_PREFIX}${String(code || '').trim().toUpperCase()}:${seat}`;
}

export function persistRoomCoachHistory(code: string, seat: number): void {
  if (!code || seat < 0 || typeof window === 'undefined') return;
  const norm = code.trim().toUpperCase();
  const key = roomHistoryStorageKey(norm, seat);
  const existing = readMergedPersistedRoomState(key);
  const sameExisting = !!existing && existing.examRoomCode === norm;
  const mergedEverAssisted =
    aiCoachState.examEverAssisted || (sameExisting && !!existing?.examEverAssisted);
  const mergedCompromised =
    aiCoachState.examCompromised || (sameExisting && !!existing?.examCompromised);
  const mergedCleanFromStart =
    aiCoachState.examCleanFromStart &&
    (!sameExisting || existing?.examCleanFromStart !== false) &&
    !mergedEverAssisted &&
    !mergedCompromised;
  const mergedReason =
    aiCoachState.examCompromiseReason ||
    (sameExisting ? existing?.examCompromiseReason ?? null : null);

  if (
    aiCoachState.examRoomCode === norm &&
    (mergedEverAssisted !== aiCoachState.examEverAssisted ||
      mergedCompromised !== aiCoachState.examCompromised ||
      mergedCleanFromStart !== aiCoachState.examCleanFromStart)
  ) {
    aiCoachState.examEverAssisted = mergedEverAssisted;
    aiCoachState.examCompromised = mergedCompromised;
    aiCoachState.examCleanFromStart = mergedCleanFromStart;
    if (mergedReason) aiCoachState.examCompromiseReason = mergedReason;
    publish();
  }

  const payload: PersistedRoomCoachState = {
    winrateHistory: aiCoachState.winrateHistory.slice(-MAX_WINRATE_HISTORY),
    lastSequenceEval: aiCoachState.lastSequenceEval,
    examRoomCode: aiCoachState.examRoomCode ?? (sameExisting ? norm : null),
    examCleanFromStart: mergedCleanFromStart,
    examEverAssisted: mergedEverAssisted,
    examCompromised: mergedCompromised,
    examCompromiseReason: mergedReason,
    updatedAt: Date.now(),
  };
  safeSessionSet(key, JSON.stringify(payload));
  try {
    const rawIdx = safeSessionGet(AI_ROOM_HISTORY_INDEX_KEY);
    const list: string[] = rawIdx ? JSON.parse(rawIdx) : [];
    const nextIdx = [key, ...(Array.isArray(list) ? list.filter((k) => k !== key) : [])];
    for (const staleKey of nextIdx.slice(MAX_PERSISTED_ROOMS)) {
      safeSessionRemove(staleKey);
    }
    safeSessionSet(AI_ROOM_HISTORY_INDEX_KEY, JSON.stringify(nextIdx.slice(0, MAX_PERSISTED_ROOMS)));
  } catch {
    /* ignore */
  }
}

export function restoreRoomCoachHistory(code: string, seat: number, maxSeq?: number): void {
  if (!code || seat < 0 || typeof window === 'undefined') return;
  const norm = code.trim().toUpperCase();
  const key = roomHistoryStorageKey(norm, seat);
  const parsed = readMergedPersistedRoomState(key);
  if (!parsed) return;
  try {
    const rawHist = Array.isArray(parsed.winrateHistory) ? parsed.winrateHistory : [];
    const filteredHist = rawHist
      .filter((item) => item && typeof item.seq === 'number' && typeof item.nextWinrate === 'number')
      .filter((item) => (typeof maxSeq === 'number' ? item.seq <= maxSeq : true))
      .sort((a, b) => a.seq - b.seq)
      .slice(-MAX_WINRATE_HISTORY);
    aiCoachState.winrateHistory = filteredHist;
    const savedLast = parsed.lastSequenceEval ?? null;
    if (savedLast && (typeof maxSeq !== 'number' || savedLast.endSeq <= maxSeq)) {
      aiCoachState.lastSequenceEval = savedLast;
    } else {
      const latestWithSeq = [...filteredHist].reverse().find((h) => h.sequenceEval)?.sequenceEval ?? null;
      aiCoachState.lastSequenceEval = latestWithSeq ? { ...latestWithSeq, showDetails: false } : null;
    }
    if (parsed.examRoomCode === norm) {
      aiCoachState.examRoomCode = parsed.examRoomCode;
      aiCoachState.examEverAssisted = !!parsed.examEverAssisted;
      aiCoachState.examCompromised = !!parsed.examCompromised;
      aiCoachState.examCleanFromStart =
        parsed.examCleanFromStart === true && !aiCoachState.examEverAssisted && !aiCoachState.examCompromised;
      aiCoachState.examCompromiseReason = parsed.examCompromiseReason ?? null;
    }
    publish();
  } catch {
    /* ignore corrupt storage */
  }
}

let activeExamTrackCode: string | null = null;
let activeExamTrackSeat = -1;
let activeExamTrackEnded = false;

export function syncExamRoomSession(
  code: string,
  seat: number,
  started: boolean,
  ended: boolean,
  ownHasSubmittedAction = false,
): void {
  if (!code || seat < 0 || !started) return;
  const norm = code.trim().toUpperCase();
  const key = roomHistoryStorageKey(norm, seat);
  activeExamTrackCode = norm;
  activeExamTrackSeat = seat;
  activeExamTrackEnded = ended;

  const persisted = readMergedPersistedRoomState(key);
  const restored = persisted && persisted.examRoomCode === norm ? persisted : null;

  // First time seeing this room in memory: check merged persisted storage before initializing clean-start eligibility.
  if (aiCoachState.examRoomCode !== norm) {
    aiCoachState.examRoomCode = norm;
    if (restored) {
      aiCoachState.examEverAssisted = !!restored.examEverAssisted;
      aiCoachState.examCompromised = !!restored.examCompromised;
      aiCoachState.examCleanFromStart =
        restored.examCleanFromStart === true && !aiCoachState.examEverAssisted && !aiCoachState.examCompromised;
      aiCoachState.examCompromiseReason = restored.examCompromiseReason ?? null;
    } else {
      // RT-78: Positive clean-start registration checks whether CURRENT PLAYER has submitted any action yet
      // (so Seat 0 Bot or faster peers in simultaneous phases advancing `room.seq >= 1` never falsely accuse honest players!).
      const cleanStart = aiCoachState.coachMode === 'exam' && !ended && !ownHasSubmittedAction;
      aiCoachState.examCleanFromStart = cleanStart;
      aiCoachState.examEverAssisted = false;
      aiCoachState.examCompromised = aiCoachState.coachMode === 'exam' && !cleanStart;
      aiCoachState.examCompromiseReason =
        aiCoachState.examCompromised
          ? (ended
            ? '对局结束后才切入考核模式，非全程独立完赛'
            : '非本人首步即进入考核模式，无法认定全程零提示')
          : null;
    }
    publish();
    persistRoomCoachHistory(norm, seat);
  } else if (restored) {
    // Re-apply monotonic OR from storage in case another tab tainted localStorage before/during mount.
    let taintChanged = false;
    if (restored.examEverAssisted && !aiCoachState.examEverAssisted) {
      aiCoachState.examEverAssisted = true;
      aiCoachState.examCleanFromStart = false;
      taintChanged = true;
    }
    if (restored.examCompromised && !aiCoachState.examCompromised) {
      aiCoachState.examCompromised = true;
      aiCoachState.examCleanFromStart = false;
      aiCoachState.examCompromiseReason =
        aiCoachState.examCompromiseReason || restored.examCompromiseReason || null;
      taintChanged = true;
    }
    if (restored.examCleanFromStart === false && aiCoachState.examCleanFromStart) {
      aiCoachState.examCleanFromStart = false;
      taintChanged = true;
    }
    if (taintChanged) {
      publish();
      persistRoomCoachHistory(norm, seat);
    }
  }

  // If currently in `exam` mode, enforce that any mid-game/post-game entry or prior assistance marks compromised!
  if (aiCoachState.coachMode === 'exam') {
    if (!aiCoachState.examCleanFromStart || aiCoachState.examEverAssisted) {
      if (!aiCoachState.examCompromised) {
        aiCoachState.examCompromised = true;
        aiCoachState.examCompromiseReason = aiCoachState.examEverAssisted
          ? '本局此前曾获取 AI 实时提示或辅助建议'
          : ended
            ? '对局结束后才切入考核模式，非全程独立完赛'
            : '非本人首步即进入考核模式，无法认定全程零提示';
        publish();
        persistRoomCoachHistory(norm, seat);
      }
    }
  }
}

export function markExamAssisted(
  code: string,
  seat: number,
  reason = '本局曾获取 AI 实时提示或辅助建议',
): void {
  if (!code) return;
  const norm = code.trim().toUpperCase();
  let changed = false;
  if (aiCoachState.examRoomCode !== norm) {
    aiCoachState.examRoomCode = norm;
    changed = true;
  }
  if (!aiCoachState.examEverAssisted) {
    aiCoachState.examEverAssisted = true;
    changed = true;
  }
  if (aiCoachState.examCleanFromStart) {
    aiCoachState.examCleanFromStart = false;
    changed = true;
  }
  if (aiCoachState.coachMode === 'exam' && !aiCoachState.examCompromised) {
    aiCoachState.examCompromised = true;
    aiCoachState.examCompromiseReason = reason;
    changed = true;
  }
  if (changed) {
    publish();
    if (seat >= 0) persistRoomCoachHistory(norm, seat);
  }
}

export function markExamCompromised(code: string, seat: number, reason = '对局中途曾切换至非考核模式'): void {
  if (!code) return;
  const norm = code.trim().toUpperCase();
  const sameRoomAlreadyCompromised =
    aiCoachState.examRoomCode === norm && aiCoachState.examCompromised && !!aiCoachState.examCompromiseReason;
  aiCoachState.examRoomCode = norm;
  aiCoachState.examCleanFromStart = false;
  aiCoachState.examCompromised = true;
  if (!sameRoomAlreadyCompromised) {
    aiCoachState.examCompromiseReason = reason;
  }
  publish();
  if (seat >= 0) {
    persistRoomCoachHistory(norm, seat);
  }
}

// ---------------------------------------------------------------------------
// Centralized single-flight `/hint` & `/analysis` controllers (`RT-42`)
// Eliminates concurrent race between `AiCoachPanel` and `TrainingAssist`.
// Also maintains a bounded per-seq silent pre-hint cache + non-aborting
// in-flight registry so rapid clicks never discard already-computed CPU hints.
// ---------------------------------------------------------------------------
let interactiveHintAbort: AbortController | null = null;
let interactiveHintReqSeq = 0;
let silentHintAbort: AbortController | null = null;
let silentHintReqSeq = 0;

const MAX_SILENT_HINT_CACHE = 24;
const MAX_SILENT_INFLIGHT = 3;
const silentHintCache = new Map<string, TrainingHint>();
const silentHintInFlight = new Map<string, { ac: AbortController; promise: Promise<TrainingHint | null> }>();

let sharedAnalysisAbort: AbortController | null = null;
let sharedAnalysisKey = '';
let sharedAnalysisPromise: Promise<TrainingAnalysis | null> | null = null;

function silentSeqKey(roomCode: string, seat: number, seq: number): string {
  return `${String(roomCode || '').trim().toUpperCase()}:${seat}:${Math.trunc(seq)}`;
}

function hintResolvedSeq(hint: TrainingHint | null | undefined): number | null {
  if (!hint) return null;
  const evSeq = hint.hintMeta?.evaluatedSeq;
  if (typeof evSeq === 'number' && Number.isFinite(evSeq)) return Math.trunc(evSeq);
  if (typeof hint.seq === 'number' && Number.isFinite(hint.seq)) return Math.trunc(hint.seq);
  return null;
}

export function cachePreHint(roomCode: string, seat: number, seq: number, hint: TrainingHint): void {
  if (!roomCode || seat < 0 || !Number.isFinite(seq) || !hint) return;
  const key = silentSeqKey(roomCode, seat, seq);
  if (silentHintCache.has(key)) silentHintCache.delete(key);
  silentHintCache.set(key, hint);
  while (silentHintCache.size > MAX_SILENT_HINT_CACHE) {
    const oldest = silentHintCache.keys().next().value;
    if (oldest !== undefined) silentHintCache.delete(oldest);
    else break;
  }
}

export function getCachedPreHint(roomCode: string, seat: number, seq: number): TrainingHint | null {
  if (!roomCode || seat < 0 || !Number.isFinite(seq)) return null;
  const target = Math.trunc(seq);
  if (aiCoachState.liveHint && aiCoachState.liveHint.player === seat && hintResolvedSeq(aiCoachState.liveHint) === target) {
    return aiCoachState.liveHint;
  }
  if (aiCoachState.silentPreHint) {
    const sp = aiCoachState.silentPreHint;
    if (sp.seq === target || hintResolvedSeq(sp.hint) === target) {
      return sp.hint;
    }
  }
  return silentHintCache.get(silentSeqKey(roomCode, seat, target)) ?? null;
}

export async function awaitInFlightSilentHint(
  roomCode: string,
  seat: number,
  seq: number,
): Promise<TrainingHint | null> {
  const cached = getCachedPreHint(roomCode, seat, seq);
  if (cached) return cached;
  const inflight = silentHintInFlight.get(silentSeqKey(roomCode, seat, seq));
  if (!inflight) return null;
  try {
    const res = await inflight.promise;
    if (res) return res;
  } catch {
    /* ignore */
  }
  return getCachedPreHint(roomCode, seat, seq);
}

function evictSilentHintsForSeqs(seqs: Set<number>): void {
  if (seqs.size === 0) return;
  for (const key of [...silentHintCache.keys()]) {
    const parts = key.split(':');
    const sq = Number(parts[parts.length - 1]);
    if (seqs.has(sq)) silentHintCache.delete(key);
  }
  for (const [key, entry] of [...silentHintInFlight.entries()]) {
    const parts = key.split(':');
    const sq = Number(parts[parts.length - 1]);
    if (seqs.has(sq)) {
      entry.ac.abort();
      silentHintInFlight.delete(key);
    }
  }
}

function clearSilentHintTracking(): void {
  for (const entry of silentHintInFlight.values()) {
    entry.ac.abort();
  }
  silentHintInFlight.clear();
  silentHintCache.clear();
}

export function abortSharedHintRequests(): void {
  interactiveHintAbort?.abort();
  interactiveHintAbort = null;
  interactiveHintReqSeq += 1;
  silentHintAbort?.abort();
  silentHintAbort = null;
  silentHintReqSeq += 1;
  clearSilentHintTracking();
  if (aiCoachState.hintLoading) {
    aiCoachState.hintLoading = false;
    publish();
  }
}

export function abortSharedCoachRequests(): void {
  interactiveHintAbort?.abort();
  interactiveHintAbort = null;
  interactiveHintReqSeq += 1;
  silentHintAbort?.abort();
  silentHintAbort = null;
  silentHintReqSeq += 1;
  clearSilentHintTracking();
  sharedAnalysisAbort?.abort();
  sharedAnalysisAbort = null;
  sharedAnalysisKey = '';
  sharedAnalysisPromise = null;
  if (aiCoachState.hintLoading || aiCoachState.analysisLoading) {
    aiCoachState.hintLoading = false;
    aiCoachState.analysisLoading = false;
    publish();
  }
}

export interface SharedHintRequestOptions {
  roomCode: string;
  seat: number;
  token: string;
  url: string;
  silent?: boolean;
  /** Expected room sequence for per-seq silent caching & non-destructive handoff. */
  seq?: number;
  /** Optional check to ensure room/seat identity hasn't changed while in flight. */
  isStillCurrent?: () => boolean;
}

/**
 * Unified single-flight `/hint` fetcher shared by `AiCoachPanel` and `TrainingAssist`.
 * - `silent=true`: uses an independent lane for `winrate` spoiler-free pre-sampling; NEVER writes `liveHint`.
 *   Keeps previous seq's in-flight request alive into `silentHintCache` instead of aborting mid-CPU search.
 * - `silent=false`: aborts any previous interactive `/hint` across both UI components, blocks `exam`/`winrate`
 *   spoiler leaks, records `markExamAssisted`, and atomically updates shared `hintLoading`/`liveHint`/`silentPreHint`.
 */
export async function requestSharedHint(opts: SharedHintRequestOptions): Promise<TrainingHint | null> {
  const { roomCode, seat, token, url, silent = false, seq, isStillCurrent } = opts;
  if (!roomCode || !token || seat < 0) return null;

  // Hard spoiler & exam guard for interactive (non-silent) requests:
  if (!silent && (aiCoachState.coachMode === 'exam' || aiCoachState.coachMode === 'winrate')) {
    return null;
  }

  if (!silent) {
    markExamAssisted(roomCode, seat);
    interactiveHintAbort?.abort();
    const ac = new AbortController();
    interactiveHintAbort = ac;
    const myReq = ++interactiveHintReqSeq;
    aiCoachState.hintLoading = true;
    aiCoachState.hintError = null;
    publish();

    try {
      const res = await fetch(url, {
        method: 'GET',
        headers: { Authorization: `Bearer ${token}` },
        signal: ac.signal,
      });
      const data = await res.json();
      if (ac.signal.aborted || myReq !== interactiveHintReqSeq || (isStillCurrent && !isStillCurrent())) {
        return null;
      }
      if (!res.ok) throw Error(data?.error || '获取提示失败');
      const typed = data as TrainingHint;
      // Re-verify mode in case user switched into `exam` or `winrate` while fetch was in flight.
      if (aiCoachState.coachMode === 'exam' || aiCoachState.coachMode === 'winrate') {
        return null;
      }
      const rSeq = hintResolvedSeq(typed);
      if (rSeq !== null) cachePreHint(roomCode, seat, rSeq, typed);
      setLiveHint(typed);
      return typed;
    } catch (e) {
      if (ac.signal.aborted || myReq !== interactiveHintReqSeq || (isStillCurrent && !isStillCurrent())) {
        return null;
      }
      const msg = e instanceof Error ? e.message : String(e);
      setHintError(msg);
      throw e;
    } finally {
      if (myReq === interactiveHintReqSeq) {
        setHintLoading(false);
      }
    }
  } else {
    // Silent pre-hint lane (`winrate` mode pre-move sampling) — never aborts or mutates interactive loading state.
    const hasSeq = typeof seq === 'number' && Number.isFinite(seq);
    const trackKey = hasSeq ? silentSeqKey(roomCode, seat, seq) : '';
    if (trackKey) {
      const prevSame = silentHintInFlight.get(trackKey);
      if (prevSame) {
        prevSame.ac.abort();
        silentHintInFlight.delete(trackKey);
      }
      while (silentHintInFlight.size >= MAX_SILENT_INFLIGHT) {
        const oldestKey = silentHintInFlight.keys().next().value;
        if (oldestKey === undefined) break;
        const oldestEntry = silentHintInFlight.get(oldestKey);
        oldestEntry?.ac.abort();
        silentHintInFlight.delete(oldestKey);
      }
    } else {
      silentHintAbort?.abort();
    }

    const ac = new AbortController();
    silentHintAbort = ac;
    const myReq = ++silentHintReqSeq;

    const promise = (async (): Promise<TrainingHint | null> => {
      try {
        const res = await fetch(url, {
          method: 'GET',
          headers: { Authorization: `Bearer ${token}` },
          signal: ac.signal,
        });
        const data = await res.json();
        if (ac.signal.aborted || (isStillCurrent && !isStillCurrent())) {
          return null;
        }
        if (!res.ok) throw Error(data?.error || '获取胜率预估失败');
        const typed = data as TrainingHint;
        const rSeq = hintResolvedSeq(typed);
        if (rSeq !== null) {
          cachePreHint(roomCode, seat, rSeq, typed);
        }
        if (myReq !== silentHintReqSeq) {
          // Newer silent request has started for a subsequent seq, so keep this result in cache only.
          return null;
        }
        return typed;
      } catch {
        return null;
      } finally {
        if (trackKey && silentHintInFlight.get(trackKey)?.ac === ac) {
          silentHintInFlight.delete(trackKey);
        }
      }
    })();

    if (trackKey) {
      silentHintInFlight.set(trackKey, { ac, promise });
    }
    return promise;
  }
}

export interface SharedAnalysisRequestOptions {
  roomCode: string;
  seat: number;
  token: string;
  force?: boolean;
}

/**
 * Deduplicated single-flight `GET /api/rooms/{code}/analysis` shared by `AiCoachPanel` (exam auto-report)
 * and `TrainingAssist` (post-game K-line review).
 */
export async function requestSharedAnalysis(
  opts: SharedAnalysisRequestOptions,
): Promise<TrainingAnalysis | null> {
  const { roomCode, seat, token, force = false } = opts;
  if (!roomCode || !token || seat < 0) return null;
  const norm = roomCode.trim().toUpperCase();
  const key = `${norm}:${seat}`;

  if (!force && sharedAnalysisPromise && sharedAnalysisKey === key) {
    return sharedAnalysisPromise;
  }

  sharedAnalysisAbort?.abort();
  const ac = new AbortController();
  sharedAnalysisAbort = ac;
  sharedAnalysisKey = key;
  aiCoachState.analysisLoading = true;
  aiCoachState.analysisError = null;
  publish();

  const promise = (async (): Promise<TrainingAnalysis | null> => {
    try {
      const res = await fetch(`/api/rooms/${encodeURIComponent(norm)}/analysis`, {
        method: 'GET',
        headers: { Authorization: `Bearer ${token}` },
        signal: ac.signal,
      });
      const data = await res.json();
      if (ac.signal.aborted || sharedAnalysisKey !== key) return null;
      if (!res.ok) throw Error(data?.error || '获取赛后分析失败');
      const typed = data as TrainingAnalysis;
      aiCoachState.postGameAnalysis = typed;
      aiCoachState.analysisError = null;
      publish();
      return typed;
    } catch (e) {
      if (ac.signal.aborted || sharedAnalysisKey !== key) return null;
      aiCoachState.analysisError = e instanceof Error ? e.message : String(e);
      publish();
      throw e;
    } finally {
      if (sharedAnalysisKey === key) {
        aiCoachState.analysisLoading = false;
        sharedAnalysisPromise = null;
        publish();
      }
    }
  })();

  sharedAnalysisPromise = promise;
  return promise;
}

export function clearCoachState(): void {
  abortSharedCoachRequests();
  activeExamTrackCode = null;
  activeExamTrackSeat = -1;
  activeExamTrackEnded = false;
  aiCoachState.liveHint = null;
  aiCoachState.lastVObs = null;
  aiCoachState.lastHintMeta = null;
  aiCoachState.hintLoading = false;
  aiCoachState.hintError = null;
  aiCoachState.lastCoachFeedback = null;
  aiCoachState.silentPreHint = null;
  aiCoachState.winrateHistory = [];
  aiCoachState.selectedHistorySeq = null;
  aiCoachState.lastWinrateDelta = null;
  aiCoachState.activeSequence = null;
  aiCoachState.lastSequenceEval = null;
  aiCoachState.sequenceSettling = false;
  aiCoachState.postGameAnalysis = null;
  aiCoachState.analysisLoading = false;
  aiCoachState.analysisError = null;
  aiCoachState.activeReviewSeq = null;
  aiCoachState.examRoomCode = null;
  aiCoachState.examCleanFromStart = false;
  aiCoachState.examEverAssisted = false;
  aiCoachState.examCompromised = false;
  aiCoachState.examCompromiseReason = null;
  publish();
}

let initialized = false;

/**
 * Re-reads persisted preferences from localStorage and syncs changes across tabs.
 * Enforces cross-tab exam integrity (`RT-06`): switching out of `exam` in another tab
 * immediately marks the active exam match as compromised.
 */
export function initAiCoachStorage(): void {
  if (typeof window === 'undefined' || initialized) return;
  initialized = true;
  aiCoachState.coachMode = readCoachMode();
  aiCoachState.coachBudgetMode = readCoachBudgetMode();
  aiCoachState.showAiBadges = readShowAiBadges();
  aiCoachState.completedExercises = readCompletedExercises();
  publish();

  window.addEventListener('storage', (event) => {
    const prevMode = aiCoachState.coachMode;
    if (
      event.key === null ||
      event.key === AI_COACH_MODE_KEY ||
      event.key === AI_COACH_BUDGET_KEY ||
      event.key === AI_BADGES_KEY ||
      event.key === AI_EXERCISE_PROGRESS_KEY
    ) {
      const nextMode = readCoachMode();
      if (nextMode !== prevMode) {
        abortSharedHintRequests();
        aiCoachState.liveHint = null;
        aiCoachState.lastHintMeta = null;
        aiCoachState.silentPreHint = null;
        aiCoachState.hintError = null;
      }
      aiCoachState.coachMode = nextMode;
      aiCoachState.coachBudgetMode = readCoachBudgetMode();
      aiCoachState.showAiBadges = readShowAiBadges();
      aiCoachState.completedExercises = readCompletedExercises();
      // RT-06: Catch cross-tab silent switch out of `exam` mode during an active match!
      if (
        prevMode === 'exam' &&
        nextMode !== 'exam' &&
        activeExamTrackCode &&
        !activeExamTrackEnded
      ) {
        markExamCompromised(
          activeExamTrackCode,
          activeExamTrackSeat,
          '其他标签页在对局中途切出了考核模式',
        );
        return;
      }
      // RT-06: Catch cross-tab switch INTO `exam` mid-game/post-game without clean start!
      if (
        prevMode !== 'exam' &&
        nextMode === 'exam' &&
        activeExamTrackCode &&
        (!aiCoachState.examCleanFromStart || aiCoachState.examEverAssisted)
      ) {
        markExamCompromised(
          activeExamTrackCode,
          activeExamTrackSeat,
          activeExamTrackEnded
            ? '对局结束后才切入考核模式，非全程独立完赛'
            : '其他标签页中途切入考核模式，非全程零提示',
        );
        return;
      }
      publish();
    } else if (
      activeExamTrackCode &&
      activeExamTrackSeat >= 0 &&
      event.key === roomHistoryStorageKey(activeExamTrackCode, activeExamTrackSeat)
    ) {
      if (event.newValue) {
        try {
          const parsed = JSON.parse(event.newValue) as Partial<PersistedRoomCoachState>;
          if (parsed.examRoomCode === activeExamTrackCode) {
            aiCoachState.examEverAssisted = aiCoachState.examEverAssisted || !!parsed.examEverAssisted;
            if (parsed.examCompromised) {
              aiCoachState.examCompromised = true;
              aiCoachState.examCleanFromStart = false;
              aiCoachState.examCompromiseReason =
                aiCoachState.examCompromiseReason || parsed.examCompromiseReason || null;
            }
            if (parsed.examCleanFromStart === false || aiCoachState.examEverAssisted) {
              aiCoachState.examCleanFromStart = false;
            }
            // RT-78: Sync merged taint into this tab's sessionStorage immediately so F5 reload cannot wipe it!
            const mergedForSession: PersistedRoomCoachState = {
              winrateHistory: aiCoachState.winrateHistory.slice(-MAX_WINRATE_HISTORY),
              lastSequenceEval: aiCoachState.lastSequenceEval,
              examRoomCode: activeExamTrackCode,
              examCleanFromStart: aiCoachState.examCleanFromStart,
              examEverAssisted: aiCoachState.examEverAssisted,
              examCompromised: aiCoachState.examCompromised,
              examCompromiseReason: aiCoachState.examCompromiseReason,
              updatedAt: Date.now(),
            };
            writeSessionOnly(event.key, JSON.stringify(mergedForSession));
            publish();
          }
        } catch {
          /* ignore */
        }
      } else if (aiCoachState.examCompromised || aiCoachState.examEverAssisted) {
        // Guard against another tab clearing localStorage to wipe an active compromise flag.
        persistRoomCoachHistory(activeExamTrackCode, activeExamTrackSeat);
      }
    }
  });
}

if (typeof window !== 'undefined') {
  initAiCoachStorage();
}
