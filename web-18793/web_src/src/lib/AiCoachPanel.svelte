<script lang="ts">
 import { onDestroy, onMount } from 'svelte';
 import {
  abortSharedCoachRequests,
  aiCoachState,
  markExamCompromised,
  requestSharedAnalysis,
  requestSharedHint,
  setCoachBudgetMode,
  setCoachMode,
  setSelectedHistorySeq,
  setSilentPreHint,
  syncExamRoomSession,
  toggleRevealLastAlternative,
  toggleSelectedHistorySeq,
  toggleSequenceDetails,
  toggleShowAiBadges,
  type CoachBudgetMode,
  type CoachMode,
  type WinrateHistoryEntry,
  type WinrateMoveGrade,
 } from './ai-coach-store.svelte';
 import {
  buildHintUrl,
  canAutoFetchCoachHint,
  extractRootWinrate,
  getHintEvaluatedSeq,
  hasOwnSubmittedAction,
  matchCandidateMeta,
  parseRecommendationMeta,
 } from './ai-coach-utils';
 import { cardHover } from './card-hover';
 import type { ReferenceCard } from './reference-types';
 import {
  getCachedBackendMeta,
  isGpuLocked,
  subscribeBackendMeta,
  type RuntimeHealthMetadata,
 } from './room-options';
 import type { Envelope, ExerciseState, HintMeta, TrainingHint } from './types';
 import { locale, t, trServer } from './i18n';

 type CoachRoom = Envelope & { state?: ExerciseState };

 interface Props {
  room: CoachRoom;
  token?: string;
  busy?: boolean;
  replaying?: boolean;
  collapsed?: boolean;
  resolveCard?: (id: string) => ReferenceCard | undefined;
  onHighlight?: (target: { cardIds: string[]; actions: string[] } | null) => void;
  onUndo?: () => void;
  onReplay?: (seq: number) => void;
  onExitReplay?: () => void;
 }

 let {
  room,
  token = '',
  busy = false,
  replaying = false,
  collapsed = false,
  resolveCard = () => undefined,
  onHighlight = () => {},
  onUndo,
  onReplay,
  onExitReplay,
 }: Props = $props();

 let isCollapsed = $state(false);
 let backendMeta = $state<RuntimeHealthMetadata | null>(getCachedBackendMeta());
 $effect(() => {
  isCollapsed = collapsed;
 });
 onMount(() => {
  return subscribeBackendMeta((meta) => {
   backendMeta = meta;
  });
 });

 let lastExamFetchKey = '';
 let lastAutoKey = '';
 let lastIdentity = '';

 const gameState = $derived(room.state);
 const ended = $derived(gameState?.phase === 'ended');
 const identity = $derived(`${room.code}:${room.you}`);
 const ownDecision = $derived(
  room.you >= 0 &&
   !!gameState &&
   gameState.phase !== 'ended' &&
   !room.botSeats?.includes(room.you) &&
   (gameState.pending.length > 0
    ? gameState.pending.some((q) => q.player === room.you)
    : gameState.phase === 'playing' && gameState.active === room.you),
 );
 const canHint = $derived(ownDecision && !busy && !replaying && !!token);
 /** Allows GPU + CPU auto-fetch on Arkos 2.0 (`18796`); forces CPU safely when `gpuLocked`. */
 const canAuto = $derived(canAutoFetchCoachHint(room, backendMeta));
 const mode = $derived(aiCoachState.coachMode);
 const isWinrateMode = $derived(mode === 'winrate' && !ended);
 const isExamMasked = $derived(mode === 'exam' && !ended);
 const examAnalysis = $derived(aiCoachState.postGameAnalysis);
 const examReportLoading = $derived(aiCoachState.analysisLoading);
 const examReportError = $derived(aiCoachState.analysisError || '');
 const examRoomMatches = $derived(aiCoachState.examRoomCode === room.code?.toUpperCase());
 const examCleanComplete = $derived(
  examRoomMatches &&
   aiCoachState.examCleanFromStart &&
   !aiCoachState.examCompromised &&
   !aiCoachState.examEverAssisted,
 );
 const examCompromised = $derived(
  examRoomMatches &&
   (aiCoachState.examCompromised || aiCoachState.examEverAssisted || !aiCoachState.examCleanFromStart),
 );
 const examCompromiseReason = $derived(
  aiCoachState.examCompromiseReason ||
   (examRoomMatches && aiCoachState.examEverAssisted
    ? '本局曾获取 AI 实时提示或辅助建议'
    : examRoomMatches && !aiCoachState.examCleanFromStart
      ? '非开局首步即进入考核模式，无法认定全程零提示'
      : null),
 );

 const hint = $derived(aiCoachState.liveHint);
 const silentPre = $derived(aiCoachState.silentPreHint);
 const coachBudgetMode = $derived(aiCoachState.coachBudgetMode);
 const loading = $derived(aiCoachState.hintLoading);
 const error = $derived(aiCoachState.hintError || '');
 const feedback = $derived(aiCoachState.lastCoachFeedback);
 const lastDelta = $derived(aiCoachState.lastWinrateDelta);
 const activeSequence = $derived(aiCoachState.activeSequence);
 const lastSeqEval = $derived(aiCoachState.lastSequenceEval);
 const seqSettling = $derived(aiCoachState.sequenceSettling);
 const history = $derived(
  aiCoachState.winrateHistory.filter((item) => item.coachMode === 'winrate' || !item.coachMode),
 );
 const selectedHistorySeq = $derived(aiCoachState.selectedHistorySeq);
 const selectedHistoryIndex = $derived(
  selectedHistorySeq !== null
   ? history.findIndex((item) => item.seq === selectedHistorySeq)
   : -1,
 );
 const selectedHistoryEntry = $derived(
  selectedHistoryIndex >= 0 ? history[selectedHistoryIndex] : null,
 );
 const stale = $derived(!!hint && (hint.seq !== room.seq || hint.player !== room.you));

 const activeHintMeta = $derived.by((): HintMeta | null => {
  if (isExamMasked) return null;
  if (isWinrateMode) {
   if (silentPre && silentPre.seq === room.seq && silentPre.hint?.hintMeta) {
    return silentPre.hint.hintMeta;
   }
   return aiCoachState.lastHintMeta;
  }
  if (hint && !stale && hint.hintMeta) {
   return hint.hintMeta;
  }
  if (mode === 'ondemand') {
   return null;
  }
  if (silentPre && silentPre.seq === room.seq && silentPre.hint?.hintMeta) {
   return silentPre.hint.hintMeta;
  }
  return aiCoachState.lastHintMeta;
 });
 const gpuLocked = $derived(isGpuLocked(backendMeta) || !!activeHintMeta?.gpuLocked);

 const nPlayers = $derived(
  activeHintMeta?.nPlayers || gameState?.players?.length || room.capacity || 2,
 );
 const isMultiPlayer = $derived(nPlayers >= 3);
 const baseWinPct = $derived(100 / Math.max(2, nPlayers));
 const baseWinLabel = $derived(nPlayers === 3 ? '33.3%' : `${baseWinPct.toFixed(0)}%`);

 const beliefShown = $derived(
  !!activeHintMeta &&
   (activeHintMeta.beliefApplied === true ||
    (activeHintMeta.beliefApplied === undefined &&
     !!activeHintMeta.beliefQueried &&
     !!activeHintMeta.searched)),
 );

 const currentWinInfo = $derived.by(() => {
  const lastVObs = aiCoachState.lastVObs;
  const fallbackMgn =
   typeof lastVObs?.v_mgn_mean === 'number' && Number.isFinite(lastVObs.v_mgn_mean)
    ? lastVObs.v_mgn_mean
    : null;
  const fallbackTurns =
   typeof lastVObs?.rem_turns_hat === 'number' && Number.isFinite(lastVObs.rem_turns_hat)
    ? lastVObs.rem_turns_hat
    : null;
  const fallbackBreaks =
   typeof lastVObs?.rem_breaks_hat === 'number' && Number.isFinite(lastVObs.rem_breaks_hat)
    ? lastVObs.rem_breaks_hat
    : null;

  if (!isWinrateMode && hint && !stale) {
   const parsed = extractRootWinrate(hint);
   if (
    parsed.rootSearchWinPct !== null ||
    parsed.winrate !== null ||
    parsed.vMgnMean !== null ||
    parsed.remTurnsHat !== null ||
    parsed.remBreaksHat !== null
   ) {
    return {
     winrate: parsed.winrate,
     searchWinrate: parsed.searched ? parsed.rootSearchWinPct : null,
     expRank: parsed.expectedRank,
     vMgnMean: parsed.vMgnMean ?? fallbackMgn,
     remTurnsHat: parsed.remTurnsHat ?? fallbackTurns,
     remBreaksHat: parsed.remBreaksHat ?? fallbackBreaks,
    };
   }
  }
  if (silentPre && silentPre.seq === room.seq) {
   const root = extractRootWinrate(silentPre.hint);
   const wr = silentPre.winrate ?? root.winrate;
   if (wr !== null || root.vMgnMean !== null || root.remTurnsHat !== null || root.remBreaksHat !== null) {
    return {
     winrate: wr,
     searchWinrate: null,
     expRank: silentPre.expectedRank ?? root.expectedRank,
     vMgnMean: root.vMgnMean ?? fallbackMgn,
     remTurnsHat: root.remTurnsHat ?? fallbackTurns,
     remBreaksHat: root.remBreaksHat ?? fallbackBreaks,
    };
   }
  }
  if (lastDelta) {
   return {
    winrate: lastDelta.nextWinrate,
    searchWinrate: null,
    expRank: null,
    vMgnMean: fallbackMgn,
    remTurnsHat: fallbackTurns,
    remBreaksHat: fallbackBreaks,
   };
  }
  if (typeof lastVObs?.winrate === 'number' && Number.isFinite(lastVObs.winrate)) {
   const pct = lastVObs.winrate <= 1 && lastVObs.winrate >= 0 ? lastVObs.winrate * 100 : lastVObs.winrate;
   return {
    winrate: pct,
    searchWinrate: null,
    expRank: null,
    vMgnMean: fallbackMgn,
    remTurnsHat: fallbackTurns,
    remBreaksHat: fallbackBreaks,
   };
  }
  if (fallbackMgn !== null || fallbackTurns !== null || fallbackBreaks !== null) {
   return {
    winrate: null,
    searchWinrate: null,
    expRank: null,
    vMgnMean: fallbackMgn,
    remTurnsHat: fallbackTurns,
    remBreaksHat: fallbackBreaks,
   };
  }
  return null;
 });

 const recs = $derived(hint?.recommendations || []);
 const recMetas = $derived(recs.map((r) => parseRecommendationMeta(r)));
 const candMetas = $derived(recs.map((r, i) => matchCandidateMeta(hint, r, i)));

 const meterWidths = $derived.by(() => {
  if (!recs.length) return [] as number[];
  const probs = recs.map(
   (_, i) =>
    candMetas[i]?.evalProbPct ??
    candMetas[i]?.searchWinPct ??
    candMetas[i]?.priorProbPct ??
    recMetas[i]?.policyProbPct ??
    null,
  );
  if (probs.some((p) => p !== null)) {
   const maxProb = Math.max(1, ...probs.map((p) => p ?? 0));
   return probs.map((p) => (p !== null ? Math.max(6, Math.min(100, (p / maxProb) * 100)) : 6));
  }
  const scores = recs.map((r) => (Number.isFinite(r.score) ? r.score : 0));
  const minS = Math.min(...scores);
  const maxS = Math.max(...scores);
  const span = maxS - minS;
  if (span <= 1e-6) return scores.map(() => 75);
  return scores.map((s) => Math.max(12, Math.min(100, ((s - minS) / span) * 88 + 12)));
 });

 // Compact inline SVG sparkline geometry for winrateHistory.
 const SP_W = 160;
 const SP_H = 50;
 const SP_PAD_X = 8;
 const SP_PAD_Y = 7;
 const sparkData = $derived.by(() => {
  if (!history.length) return null;
  const windowOffset = Math.max(0, history.length - 30);
  const pts = history.slice(-30);
  const xAt = (i: number) =>
   pts.length === 1
    ? SP_W / 2
    : SP_PAD_X + (i / (pts.length - 1)) * (SP_W - SP_PAD_X * 2);
  const yAt = (pct: number) =>
   SP_PAD_Y + ((100 - Math.max(0, Math.min(100, pct))) / 100) * (SP_H - SP_PAD_Y * 2);
  const stepX = pts.length > 1 ? (SP_W - SP_PAD_X * 2) / (pts.length - 1) : 16;
  const hitR = Math.max(3.6, Math.min(8.5, stepX * 0.48));
  const poly = pts.map((p, i) => `${xAt(i).toFixed(1)},${yAt(p.nextWinrate).toFixed(1)}`).join(' ');
  const area = `${xAt(0).toFixed(1)},${yAt(0).toFixed(1)} ${poly} ${xAt(pts.length - 1).toFixed(1)},${yAt(0).toFixed(1)}`;
  const dots = pts.map((p, i) => ({
   x: xAt(i),
   y: yAt(p.nextWinrate),
   item: p,
   globalIndex: windowOffset + i,
   isLast: i === pts.length - 1,
   isSelected: selectedHistorySeq === p.seq,
  }));
  const selectedDot = dots.find((d) => d.isSelected) ?? null;
  return { poly, area, dots, selectedDot, hitR, baseY: yAt(baseWinPct), hasLine: pts.length > 1 };
 });

 function stepSelectedHistory(offset: -1 | 1): void {
  if (selectedHistoryIndex < 0) return;
  const target = history[selectedHistoryIndex + offset];
  if (target) setSelectedHistorySeq(target.seq);
 }

 function handleSparkNodeKeydown(e: KeyboardEvent, seq: number): void {
  if (e.key === 'Enter' || e.key === ' ') {
   e.preventDefault();
   toggleSelectedHistorySeq(seq);
  } else if (e.key === 'Escape' && selectedHistorySeq !== null) {
   e.preventDefault();
   setSelectedHistorySeq(null);
  } else if (e.key === 'ArrowLeft') {
   const idx = history.findIndex((item) => item.seq === seq);
   if (idx > 0) {
    e.preventDefault();
    setSelectedHistorySeq(history[idx - 1].seq);
   }
  } else if (e.key === 'ArrowRight') {
   const idx = history.findIndex((item) => item.seq === seq);
   if (idx >= 0 && idx < history.length - 1) {
    e.preventDefault();
    setSelectedHistorySeq(history[idx + 1].seq);
   }
  }
 }

 function dotFill(item: WinrateHistoryEntry): string {
  if (item.grade === 'blunder' || item.grade === 'inaccurate') return '#c54636';
  if (item.delta !== null && item.delta < -1.5) return '#c54636';
  if (item.delta !== null && item.delta < 0 && item.grade !== 'top1') return '#c88d2c';
  return '#238959';
 }

 function sparkNodeTitle(item: WinrateHistoryEntry): string {
  const seqEv = item.sequenceEval;
  const rangeText =
   item.prevWinrate !== null
    ? `${item.prevWinrate.toFixed(1)}% → ${item.nextWinrate.toFixed(1)}%`
    : `${item.nextWinrate.toFixed(1)}%`;
  const deltaText = item.delta !== null ? ` (${fmtDelta(item.delta)})` : '';
  const agreeText =
   seqEv && seqEv.agreementPct !== null ? ` · 吻合 ${seqEv.agreementPct}%` : '';
  return `${item.turnLabel} · ${item.moveSummary} · ${rangeText}${deltaText}${agreeText}（点击回看明细）`;
 }

 const modeOptions = $derived<ReadonlyArray<{ value: CoachMode; label: string; title: string }>>([
  {
   value: 'winrate',
   label: t($locale, '胜率评测', 'Winrate'),
   title: t($locale, '无剧透默认模式：走完每步自动评估胜率变化与好坏（绝不剧透当前回合首选）', 'Spoiler-free mode: auto-evaluates winrate change after each move'),
  },
  {
   value: 'coach',
   label: t($locale, '随行教练', 'Coach'),
   title: t($locale, '每回合自动给出策略/价值或搜索建议（支持 GPU/CPU，默认跟随房间深度）与盘面高亮', 'Auto-provides AI recommendations and board highlights each turn'),
  },
  {
   value: 'ondemand',
   label: t($locale, '按需点拨', 'On-Demand'),
   title: t($locale, '仅点击「请教教练」时请求提示，避免被动剧透', 'Only fetches hints when you click Ask Coach'),
  },
  {
   value: 'exam',
   label: t($locale, '实战考核', 'Exam'),
   title: t($locale, '对局期间隐藏建议与胜率，终局后解锁完整复盘', 'Hides hints and winrate during match; unlocks full report at end'),
  },
 ]);

 const coachBudgetOptions = $derived<ReadonlyArray<{ value: CoachBudgetMode; label: string }>>([
  { value: 'room', label: t($locale, '跟随房间', 'Follow Room') },
  { value: 'low', label: t($locale, 'low · 0-sim 直出', 'low · 0-sim instant') },
  { value: 'medium', label: t($locale, 'medium · 轻搜索', 'medium · light search') },
  { value: 'high', label: t($locale, 'high · 快速搜索', 'high · fast search') },
  { value: 'max', label: t($locale, 'max · 深度搜索', 'max · deep search') },
  { value: 'ultra', label: t($locale, 'ultra · 旗舰慢棋', 'ultra · flagship search') },
 ]);

 function extractCardIds(text: string): string[] {
  return [...new Set([...text.matchAll(/\b(\d{3})\b/g)].map((m) => m[1]))].filter(
   (id) => !!resolveCard(id),
  );
 }

 function recHighlight(rec: TrainingHint['recommendations'][number]) {
  const ids = new Set<string>(extractCardIds(`${rec.label} ${(rec.reasons || []).join(' ')}`));
  const actions = new Set<string>();
  const cmd = (rec.command || {}) as Record<string, unknown>;
  if (typeof cmd.action === 'string') actions.add(cmd.action);
  if (Array.isArray(cmd.cards)) {
   for (const c of cmd.cards) {
    if (typeof c === 'string' && resolveCard(c)) ids.add(c);
   }
  }
  if (Array.isArray(cmd.slots)) {
   for (const idx of cmd.slots) {
    const cid = gameState?.display?.[Number(idx)];
    if (cid) ids.add(cid);
   }
  }
  if (typeof cmd.target === 'string') {
   for (const id of extractCardIds(cmd.target)) ids.add(id);
   if (/["']?animals["']?/.test(cmd.target)) actions.add('animals');
   if (/["']?build["']?/.test(cmd.target)) actions.add('build');
   if (/["']?cards["']?/.test(cmd.target)) actions.add('cards');
   if (/["']?association["']?/.test(cmd.target)) actions.add('association');
   if (/["']?sponsors["']?/.test(cmd.target)) actions.add('sponsors');
  }
  const lbl = rec.label || '';
  if (lbl.includes('动物') && !actions.size && /执行动物|动物卡/.test(lbl)) actions.add('animals');
  if (/执行建造|建造行动|建造卡/.test(lbl)) actions.add('build');
  if (/执行卡牌|卡牌行动|卡牌卡/.test(lbl)) actions.add('cards');
  if (/执行协会|协会行动|协会卡/.test(lbl)) actions.add('association');
  if (/执行赞助商|赞助商行动|赞助商卡/.test(lbl)) actions.add('sponsors');
  return ids.size || actions.size ? { cardIds: [...ids], actions: [...actions] } : null;
 }

 function formatScore(val: number): string {
  return Number.isFinite(val) ? val.toFixed(2) : '—';
 }

 function fmtDelta(val: number): string {
  return `${val >= 0 ? '+' : ''}${val.toFixed(1)}%`;
 }

 function fmtSigned(val: number, digits = 1): string {
  return `${val >= 0 ? '+' : ''}${val.toFixed(digits)}`;
 }

 function formatShortModel(meta: HintMeta): string {
  const raw = `${meta.model || ''} ${meta.modelLabel || ''}`;
  if (/arkos[-_\s]*2\.?2.*universal|v21u|u22/i.test(raw)) return 'Arkos 2.2 Universal';
  if (/arkos[-_\s]*2\.?2|1\.80\s*b|v21fp/i.test(raw)) return 'Arkos 2.2 1.80B';
  if (/5\.?5\s*b|arkos-?2\.0-?5\.5b/i.test(raw)) return 'Arkos 2.0 5.5B';
  if (/4\.?5\s*b|arkos-?2\.0-?4\.5b/i.test(raw)) return 'Arkos 2.0 4.5B';
  const verMatch = raw.match(/arkos[-_\s]*2\.?0[^\d]*(\d+(?:\.\d+)?)\s*b/i);
  if (verMatch) return `Arkos 2.0 ${verMatch[1]}B`;
  if (/arkos\s*2\.?0/i.test(raw)) return 'Arkos 2.0';
  if (/1\.9|universal/i.test(raw)) return 'Arkos 1.9';
  if (/1\.8/i.test(raw)) return 'Arkos 1.8';
  return meta.modelLabel || meta.model || 'Arkos AI';
 }

 function formatShortBudgetTag(meta: HintMeta): string {
  const lbl = meta.budgetLabel || '';
  if (/v10[-_\s]*apex[-_\s]*mp/i.test(lbl)) return 'v10-Apex-MP';
  if (/v10[-_\s]*pro[-_\s]*mp/i.test(lbl)) return 'v10-Pro-MP';
  if (/v10[-_\s]*fast[-_\s]*mp/i.test(lbl)) return 'v10-Fast-MP';
  if (/v10[-_\s]*light[-_\s]*mp/i.test(lbl)) return 'v10-Light-MP';
  if (/v10[-_\s]*apex/i.test(lbl)) return 'v10-Apex';
  if (/v10[-_\s]*pro/i.test(lbl)) return 'v10-Pro';
  if (/v10[-_\s]*fast/i.test(lbl)) return 'v10-Fast';
  if (/v10[-_\s]*light/i.test(lbl)) return 'v10-Light';
  if (/v4\.3[-_\s]*titan/i.test(lbl)) return 'v4.3-Titan';
  if (/v4\.3[-_\s]*pro/i.test(lbl)) return 'v4.3-Pro';
  if (/v4\.3[-_\s]*fast/i.test(lbl)) return 'v4.3-Fast';
  if (/v4\.3[-_\s]*light/i.test(lbl)) return 'v4.3-Light';
  if (/gen4[-_\s]*titan/i.test(lbl)) return 'Gen4_Titan';
  if (/studentt/i.test(lbl)) return 'studentT_v64';
  if (/macropro/i.test(lbl)) return 'macropro';
  if (/macrofast/i.test(lbl)) return 'macrofast';
  if (/0[-_\s]*sim|直出|无搜索/i.test(lbl)) return '0-sim';
  return lbl.split('·')[1]?.trim() || '';
 }

 function formatModelDepthPill(meta: HintMeta): string {
  const parts = [formatShortModel(meta)];
  if (meta.budget) parts.push(meta.budget);
  const tag = formatShortBudgetTag(meta);
  if (tag && tag !== meta.budget) parts.push(tag);
  return parts.join(' · ');
 }

 function formatSearchStatus(meta: HintMeta): string {
  if (meta.searched) {
   const st = meta.searchStats;
   const wall =
    typeof st?.wall_ms === 'number' && Number.isFinite(st.wall_ms)
     ? `${Math.round(st.wall_ms)}ms`
     : '';
   const nodes =
    st && (typeof st.pol_states === 'number' || typeof st.val_states === 'number')
     ? `${st.pol_states ?? 0}p/${st.val_states ?? 0}v`
     : '';
   const detail = [wall, nodes].filter(Boolean).join(' · ');
   return detail ? `🔍 搜索 ${detail}` : '🔍 MacroSearch 已搜索';
  }
  if (meta.smartSkipped) return '⚡ 高置信快跳';
  if (meta.vObs?.source === 'v_obs_endgame_rollout') return '🎯 终局零泄密推演 V_obs';
  if (meta.vObs) return '⚡ 0-sim V_obs';
  return '⚡ 0-sim 策略/价值直出';
 }

 function rankTag(idx: number): string {
  if (idx === 0) return '#1 一选';
  if (idx === 1) return '#2 次选';
  if (idx === 2) return '#3 备选';
  return `#${idx + 1}`;
 }

 function gradeLabel(grade: WinrateMoveGrade): string {
  if (grade === 'top1') return '✨ 最佳';
  if (grade === 'good') return '✨ 好手';
  if (grade === 'steady') return '👍 稳健';
  if (grade === 'inaccurate') return '⚠️ 略缓';
  if (grade === 'blunder') return '🔻 失误';
  return '已记录';
 }

 function handleBudgetModeChange(next: string): void {
  if (
   next === 'room' ||
   next === 'low' ||
   next === 'medium' ||
   next === 'high' ||
   next === 'max' ||
   next === 'ultra'
  ) {
   setCoachBudgetMode(next);
  }
 }

 function handleSelectMode(next: CoachMode): void {
  if (next === mode) return;
  if (mode === 'exam' && next !== 'exam' && room.started && !ended && room.you >= 0) {
   if (typeof window !== 'undefined') {
    const ok = window.confirm(
     '当前处于实战考核模式，对局中途切换模式查看提示将标记本局为「考核中断」，确定切换吗？',
    );
    if (!ok) return;
   }
   markExamCompromised(room.code, room.you, '对局中途曾切出考核模式');
  }
  if (
   mode !== 'exam' &&
   next === 'exam' &&
   room.started &&
   room.you >= 0 &&
   (ended || hasOwnSubmittedAction(room) || !aiCoachState.examCleanFromStart || aiCoachState.examEverAssisted)
  ) {
   markExamCompromised(
    room.code,
    room.you,
    ended
     ? '对局结束后才切入考核模式，非全程独立完赛'
     : '非本人首步即切入考核模式（此前曾开启提示或辅助视图）',
   );
  }
  lastAutoKey = '';
  onHighlight(null);
  setCoachMode(next);
 }

 async function fetchExamAnalysis(force = false): Promise<void> {
  if (!room.code || !token || room.you < 0 || !ended) return;
  try {
   await requestSharedAnalysis({
    roomCode: room.code,
    seat: room.you,
    token,
    force,
   });
  } catch {
   /* error stored in shared aiCoachState.analysisError */
  }
 }

 async function fetchHint(silent: boolean): Promise<void> {
  if (!room.code || !token || room.you < 0 || !canHint) return;
  const reqId = identity;
  const reqSeq = room.seq;
  const reqMode = silent ? 'winrate' : aiCoachState.coachMode;
  const reqBudget = aiCoachState.coachBudgetMode;
  if (!silent) onHighlight(null);

  try {
   const url = buildHintUrl(room.code, room, reqMode, reqBudget, undefined, backendMeta);
   const typed = await requestSharedHint({
    roomCode: room.code,
    seat: room.you,
    token,
    url,
    silent,
    seq: reqSeq,
    isStillCurrent: () => reqId === identity,
   });
   if (!typed || reqId !== identity) return;
   const resolvedSeq = getHintEvaluatedSeq(typed) ?? typed.seq;
   if (silent && resolvedSeq !== room.seq) return;
   const root = extractRootWinrate(typed);
   setSilentPreHint({
    seq: resolvedSeq,
    winrate: root.winrate,
    expectedRank: root.expectedRank,
    hint: typed,
   });
  } catch {
   /* interactive errors already recorded in shared aiCoachState.hintError */
  }
 }

 // Clear transient fetch state when room or seat changes.
 $effect(() => {
  if (identity !== lastIdentity) {
   lastIdentity = identity;
   lastAutoKey = '';
   lastExamFetchKey = '';
   abortSharedCoachRequests();
   onHighlight(null);
  }
 });

 // Track exam session integrity & auto-fetch exam summary upon match end.
 $effect(() => {
  if (room.code && room.you >= 0 && room.started) {
   syncExamRoomSession(room.code, room.you, room.started, ended, hasOwnSubmittedAction(room));
  }
  if (mode === 'exam' && ended && room.code && token && room.you >= 0 && !examAnalysis) {
   const key = `${identity}:exam-end`;
   if (lastExamFetchKey !== key) {
    lastExamFetchKey = key;
    void fetchExamAnalysis(false);
   }
  }
 });

 // Auto-fetch in `winrate` (silent, zero spoilers) and `coach` modes; respects `gpuLocked` via `buildHintUrl`.
 $effect(() => {
  const m = aiCoachState.coachMode;
  const bm = aiCoachState.coachBudgetMode;
  const linkedRoomBudget = m === 'coach' && bm === 'room' ? room.botBudget || '' : '';
  if ((m !== 'winrate' && m !== 'coach') || isExamMasked || !canAuto || !canHint) {
   return;
  }
  const key = `${identity}:${m}:${room.seq}:${bm}:${linkedRoomBudget}`;
  if (lastAutoKey === key) return;
  lastAutoKey = key;
  void fetchHint(m === 'winrate');
 });

 $effect(() => {
  if (stale || isWinrateMode || isExamMasked) onHighlight(null);
 });

 onDestroy(() => {
  abortSharedCoachRequests();
  onHighlight(null);
 });
</script>

<section class="coach-panel" data-testid="ai-coach-panel" aria-label={t($locale, 'Arkos AI 教练面板', 'Arkos AI Coach Panel')}>
 <div class="coach-head">
  <div class="coach-title-row">
   <strong>{t($locale, 'Arkos AI 教练', 'Arkos AI Coach')}</strong>
   <button
    type="button"
    class="coach-collapse-btn"
    aria-expanded={!isCollapsed}
    onclick={() => (isCollapsed = !isCollapsed)}
   >
    {isCollapsed ? t($locale, '展开', 'Expand') : t($locale, '收起', 'Collapse')}
   </button>
  </div>
  <div class="coach-controls">
   <div class="coach-mode-group" role="group" aria-label={t($locale, '教练模式', 'Coach Mode')}>
    {#each modeOptions as opt (opt.value)}
     <button
      type="button"
      class:active={mode === opt.value}
      aria-pressed={mode === opt.value}
      title={opt.title}
      onclick={() => handleSelectMode(opt.value)}
     >
      {opt.label}
     </button>
    {/each}
   </div>
   {#if !isExamMasked && room.engine === 'python'}
    <div class="coach-budget-row">
     <label class="coach-budget-lbl" for="coach-budget-select">{t($locale, '教练深度', 'Depth')}</label>
     <select
      id="coach-budget-select"
      class="coach-budget-select"
      data-testid="coach-budget-select"
      aria-label={t($locale, '教练深度', 'Coach Depth')}
      title={isWinrateMode
       ? t($locale, '胜率评测下选择「跟随房间」默认使用 fast 0-sim V_obs（GPU ~26ms / CPU 瞬出）；也可手动覆盖', 'Winrate mode uses fast 0-sim V_obs by default')
       : t($locale, '随行教练/按需点拨选择「跟随房间」自动联动房间思考深度，也可单独覆盖', 'Follows room search depth or overrides per-panel')}
      value={coachBudgetMode}
      onchange={(e) => handleBudgetModeChange(e.currentTarget.value)}
     >
      {#each coachBudgetOptions as opt (opt.value)}
       <option value={opt.value}>{opt.label}</option>
      {/each}
     </select>
    </div>
   {/if}
   {#if !isWinrateMode && !isExamMasked}
    <div class="coach-action-row">
     <button
      type="button"
      class="coach-toggle-btn"
      class:active={aiCoachState.showAiBadges}
      aria-pressed={aiCoachState.showAiBadges}
      title={t($locale, '在行动卡、手牌与展示区标出 AI 推荐徽章', 'Show AI top-1 badges on action cards, hand, and display')}
      onclick={toggleShowAiBadges}
     >
      {t($locale, '标出推荐', 'Badges')}
     </button>
     {#if room.you >= 0 && !ended}
      <button
       type="button"
       class="coach-ask-btn"
       disabled={loading || !canHint}
       onclick={() => {
        lastAutoKey = `${identity}:${mode}:${room.seq}:${coachBudgetMode}:${mode === 'coach' && coachBudgetMode === 'room' ? room.botBudget || '' : ''}`;
        void fetchHint(false);
       }}
      >
       {loading ? t($locale, '分析中…', 'Analyzing…') : hint && !stale ? t($locale, '刷新', 'Refresh') : t($locale, '请教教练', 'Ask Coach')}
      </button>
     {/if}
    </div>
   {/if}
  </div>
 </div>

 {#if !isCollapsed}
  <div class="coach-body">
   {#if currentWinInfo && !isExamMasked}
    <div
     class="coach-win-pill"
     data-testid="coach-current-winrate"
     title={t($locale, `${nPlayers}人局均势 ${baseWinPct.toFixed(1)}%`, `${nPlayers}P baseline ${baseWinPct.toFixed(1)}%`)}
    >
     {#if currentWinInfo.searchWinrate !== null}
      <span>{t($locale, `搜索${isMultiPlayer ? '夺冠' : '胜率'}`, isMultiPlayer ? 'Search 1st' : 'Search Win')} <b>{currentWinInfo.searchWinrate.toFixed(1)}%</b></span>
      {#if currentWinInfo.winrate !== null}
       <small class="coach-vobs-sub">0-sim {currentWinInfo.winrate.toFixed(1)}%</small>
      {/if}
     {:else if currentWinInfo.winrate !== null}
      <span>{isMultiPlayer ? t($locale, '夺冠', '1st') : t($locale, '胜率', 'Win')} <b>{currentWinInfo.winrate.toFixed(1)}%</b></span>
     {/if}
     {#if currentWinInfo.expRank !== null}
      <span>{t($locale, '预计第 ', 'Exp #')}<b>{currentWinInfo.expRank.toFixed(2)}</b>{t($locale, ' 名', '')}</span>
     {/if}
     {#if currentWinInfo.vMgnMean !== null || currentWinInfo.remTurnsHat !== null || currentWinInfo.remBreaksHat !== null}
      <div class="coach-vobs-line" data-testid="coach-vobs-forecast">
       {#if currentWinInfo.vMgnMean !== null}
        <span>{t($locale, '预计 ', 'Est. ')}<b class:pos={currentWinInfo.vMgnMean >= 0} class:neg={currentWinInfo.vMgnMean < 0}>{fmtSigned(currentWinInfo.vMgnMean, 1)}</b>{t($locale, ' 分', ' VP')}</span>
       {/if}
       {#if currentWinInfo.remTurnsHat !== null || currentWinInfo.remBreaksHat !== null}
        <span>
         {#if currentWinInfo.vMgnMean !== null}· {/if}~{currentWinInfo.remTurnsHat !== null ? `${Math.round(currentWinInfo.remTurnsHat)}${t($locale, ' 回合', 'T')}` : ''}{currentWinInfo.remTurnsHat !== null && currentWinInfo.remBreaksHat !== null ? ' / ' : ''}{currentWinInfo.remBreaksHat !== null ? `${currentWinInfo.remBreaksHat.toFixed(1)}${t($locale, ' 休', 'B')}` : ''}
        </span>
       {/if}
      </div>
     {/if}
    </div>
   {/if}

   {#if !isExamMasked}
    {#if activeHintMeta}
     <div class="coach-hint-meta" data-testid="coach-hint-meta">
      <span
       class="meta-pill meta-model"
       title={`${activeHintMeta.modelLabel || activeHintMeta.model || ''} ${activeHintMeta.budgetLabel || activeHintMeta.budget || ''}`.trim()}
      >
       {formatModelDepthPill(activeHintMeta)}
      </span>
      <div class="meta-sub-row">
       <span class="meta-chip" class:searched={activeHintMeta.searched}>
        {formatSearchStatus(activeHintMeta)}
       </span>
       {#if beliefShown}
        <span
         class="meta-chip belief"
         title={activeHintMeta.beliefFinalWeightedWorlds !== undefined
          ? `终局卡信念加权采样 ${activeHintMeta.beliefFinalWeightedWorlds} 世界`
          : activeHintMeta.searchStats?.bel_states !== undefined
            ? `终局卡信念采样 ${activeHintMeta.searchStats.bel_states} 态`
            : '终局卡信念已参与搜索采样'}
        >
         🧠 BeliefFinal
        </span>
       {/if}
       {#if gpuLocked || activeHintMeta.degradedReason === 'gpu_locked_by_training'}
        <span
         class="meta-chip cpu-lock"
         data-testid="coach-gpu-locked-chip"
         title={backendMeta?.gpuLockInfo?.desc ? `训练占卡：${backendMeta.gpuLockInfo.desc}` : '训练占卡期间自动采用纯 CPU 推理'}
        >
         🖥️ 纯 CPU
        </span>
       {/if}
      </div>
      {#if activeHintMeta.fallback}
       <div class="meta-fallback" data-testid="coach-hint-fallback" role="status">
        ⚠️ 推理已回退：{activeHintMeta.fallbackModel || '备选模型'}{activeHintMeta.fallbackReason ? `（${activeHintMeta.fallbackReason}）` : ''}
       </div>
      {/if}
     </div>
    {:else}
     <div class="coach-engine-note" title="实时 /hint 评估（默认联动房间深度，胜率评测下使用 0-sim V_obs）">
      评估：0-sim 策略/价值直出{gpuLocked ? ' · 纯 CPU' : ''}
     </div>
    {/if}
   {/if}

   {#if room.botStatus?.running}
    <p class="coach-thinking" role="status">
     {room.names[room.botStatus.player] || `第${room.botStatus.player + 1}席 AI`} 正在思考…
    </p>
   {/if}

   {#if activeSequence && activeSequence.steps.length > 0 && !isExamMasked}
    <div class="seq-active-card" data-testid="coach-active-sequence" role="status">
     <span>
      🔄 本段可撤回链：已走 <b>{activeSequence.steps.length}</b> 步
      {#if currentWinInfo?.winrate !== null && currentWinInfo?.winrate !== undefined}
       · 实时{isMultiPlayer ? '夺冠' : '胜率'} <b>{currentWinInfo.winrate.toFixed(1)}%</b>
      {/if}
     </span>
     <small>{seqSettling ? '正在结算…' : '越过不可撤回节点后结算总变化与吻合度'}</small>
    </div>
   {/if}

   <!-- Post-Sequence / Post-Move Winrate Delta Card (shown in winrate, coach, and ondemand modes) -->
   {#if lastSeqEval && !isExamMasked && !(isWinrateMode && room.undo?.canUndo && lastSeqEval.endSeq === room.seq)}
    <div class="wr-delta-card grade-{lastSeqEval.overallGrade}" data-testid="coach-winrate-delta" role="status">
     <div class="wr-delta-top">
      <span class="wr-grade">{gradeLabel(lastSeqEval.overallGrade)}</span>
      {#if lastSeqEval.totalDelta !== null}
       <em class="wr-num" class:pos={lastSeqEval.totalDelta >= 0} class:neg={lastSeqEval.totalDelta < 0}>
        {fmtDelta(lastSeqEval.totalDelta)}
       </em>
      {/if}
     </div>
     <p class="wr-move">
      {#if lastSeqEval.stepCount === 1 && lastSeqEval.steps[0]}
       刚完成 1 步：{lastSeqEval.steps[0].moveSummary}
      {:else}
       刚完成 {lastSeqEval.stepCount} 步动作
      {/if}
     </p>
     <p class="wr-pair">
      {#if lastSeqEval.startWinrate !== null && lastSeqEval.endWinrate !== null}
       {isMultiPlayer ? '夺冠' : '总胜率'} {lastSeqEval.startWinrate.toFixed(1)}% &thinsp;→&thinsp; <b>{lastSeqEval.endWinrate.toFixed(1)}%</b>{#if lastSeqEval.totalDelta !== null}&thinsp;({fmtDelta(lastSeqEval.totalDelta)}){/if}
      {:else if lastSeqEval.endWinrate !== null}
       当前{isMultiPlayer ? '夺冠' : '胜率'} <b>{lastSeqEval.endWinrate.toFixed(1)}%</b>
      {/if}
     </p>
     {#if isMultiPlayer && lastSeqEval.startExpectedRank !== null && lastSeqEval.endExpectedRank !== null}
      <p class="wr-rank">预计第 {lastSeqEval.startExpectedRank.toFixed(2)} &thinsp;→&thinsp; <b>{lastSeqEval.endExpectedRank.toFixed(2)}</b> 名</p>
     {/if}
     {#if lastSeqEval.headNote}
      <p class="wr-head-note">{lastSeqEval.headNote}</p>
     {/if}
     {#if lastSeqEval.agreementPct !== null}
      <p class="wr-agree" data-testid="coach-seq-agreement">
       AI 吻合度 <b>{lastSeqEval.agreementPct}%</b>（{lastSeqEval.top1Count}/{lastSeqEval.evaluatedStepCount} 一选{#if (lastSeqEval.unmatchedStepCount || 0) > 0}，{lastSeqEval.unmatchedStepCount} 步未比对{/if}）
      </p>
     {:else if lastSeqEval.evaluatedStepCount > 0}
      <p class="wr-agree" data-testid="coach-seq-agreement">
       Top-K 外（{lastSeqEval.top1Count}/{lastSeqEval.evaluatedStepCount} 一选{#if (lastSeqEval.unmatchedStepCount || 0) > 0}，{lastSeqEval.unmatchedStepCount} 步未比对{/if}）
      </p>
     {:else if (lastSeqEval.unmatchedStepCount || 0) > 0}
      <p class="wr-agree" data-testid="coach-seq-agreement">已记录 {lastSeqEval.stepCount} 步（暂未比对候选）</p>
     {/if}
     {#if lastSeqEval.showDetails && lastSeqEval.steps.length > 0}
      <ol class="seq-step-list" data-testid="coach-seq-steps">
       {#each lastSeqEval.steps as step, si (`${step.seqAfter}-${si}`)}
        <li class="seq-step-item">
         <span class="seq-step-main">
          <b>步 {si + 1}</b>：{step.moveSummary}
         </span>
         <span class="seq-step-meta">
          {#if step.grade === 'top1'}
           <em class="pos">✨ 一选 100%</em>
          {:else if step.agreementScore !== null}
           <em>吻合 {step.agreementScore}%</em>
          {:else if step.outsideTopK}
           <em>Top-K 外</em>
          {:else}
           <em>未比对</em>
          {/if}
          {#if step.evalMode === 'search' && step.searchWinPct !== null && step.searchWinPct !== undefined}
           <em> · 搜索 {step.searchWinPct.toFixed(1)}%</em>
          {/if}
          {#if step.stepDelta !== null}
           <em class:pos={step.stepDelta >= 0} class:neg={step.stepDelta < 0}> · {fmtDelta(step.stepDelta)}</em>
          {/if}
         </span>
         {#if step.grade !== 'top1' && step.top1Label}
          <span class="seq-step-alt">AI 首选：{step.top1Label}</span>
         {/if}
        </li>
       {/each}
      </ol>
     {/if}
     <div class="wr-actions">
      {#if lastSeqEval.steps.length > 0}
       <button
        type="button"
        class="wr-btn"
        aria-expanded={lastSeqEval.showDetails}
        onclick={toggleSequenceDetails}
       >
        {lastSeqEval.showDetails ? `收起 ${lastSeqEval.stepCount} 步明细` : `📋 展开这 ${lastSeqEval.stepCount} 步明细`}
       </button>
      {/if}
      {#if room.undo?.canUndo && !replaying && onUndo}
       <button type="button" class="wr-btn" disabled={busy} onclick={onUndo}>↺ 撤回对比</button>
      {/if}
     </div>
    </div>
   {:else if lastDelta && !isExamMasked && !(isWinrateMode && room.undo?.canUndo && lastDelta.seq === room.seq)}
    <div class="wr-delta-card grade-{lastDelta.grade}" data-testid="coach-winrate-delta" role="status">
     <div class="wr-delta-top">
      <span class="wr-grade">{gradeLabel(lastDelta.grade)}</span>
      {#if lastDelta.delta !== null}
       <em class="wr-num" class:pos={lastDelta.delta >= 0} class:neg={lastDelta.delta < 0}>
        {fmtDelta(lastDelta.delta)}
       </em>
      {/if}
     </div>
     <p class="wr-move">上一步：{lastDelta.moveSummary}</p>
     <p class="wr-pair">
      {#if lastDelta.prevWinrate !== null}
       {isMultiPlayer ? '夺冠' : '胜率'} {lastDelta.prevWinrate.toFixed(1)}% &thinsp;→&thinsp; <b>{lastDelta.nextWinrate.toFixed(1)}%</b>{#if lastDelta.delta !== null}&thinsp;({fmtDelta(lastDelta.delta)}){/if}
      {:else}
       当前{isMultiPlayer ? '夺冠' : '胜率'} <b>{lastDelta.nextWinrate.toFixed(1)}%</b>
      {/if}
     </p>
     {#if lastDelta.showTopAlternative && lastDelta.topLabel}
      <p class="wr-alt">上步 AI 首选：{lastDelta.topLabel}</p>
     {/if}
     <div class="wr-actions">
      {#if lastDelta.topLabel}
       <button
        type="button"
        class="wr-btn"
        onclick={toggleRevealLastAlternative}
       >
        {lastDelta.showTopAlternative ? '隐藏上步首选' : '👀 查看上一步 AI 首选'}
       </button>
      {/if}
      {#if room.undo?.canUndo && !replaying && onUndo}
       <button type="button" class="wr-btn" disabled={busy} onclick={onUndo}>↺ 撤回对比</button>
      {/if}
     </div>
    </div>
   {/if}

   <!-- Classic micro-feedback banner (only in coach/ondemand mode when no winrate delta already says it) -->
   {#if feedback && !isWinrateMode && !isExamMasked && (!lastDelta || lastDelta.seq !== feedback.seq)}
    <div
     class="coach-feedback kind-{feedback.grade}"
     data-testid="coach-micro-feedback"
     role="status"
    >
     <div class="fb-copy">
      <strong>
       {#if feedback.grade === 'top1'}
        ✨ 一选吻合
       {:else if feedback.grade === 'good'}
        👍 好手
       {:else}
        💡 与 AI 偏好不同
       {/if}
      </strong>
      <span>
       你走了「{feedback.chosenSummary}」
       {#if feedback.grade === 'diverge' && feedback.topSummary}
        · AI 一选「{feedback.topSummary}」
       {/if}
       {#if feedback.grade === 'diverge' && feedback.scoreGap !== undefined && Number.isFinite(feedback.scoreGap)}
        （差 {Math.abs(feedback.scoreGap).toFixed(2)}）
       {/if}
      </span>
     </div>
     {#if room.undo?.canUndo && !replaying && onUndo}
      <button type="button" class="fb-undo" disabled={busy} onclick={onUndo}>↺ 撤回对比</button>
     {/if}
    </div>
   {/if}

   {#if isExamMasked}
    <div class="coach-exam" data-testid="coach-exam-locked">
     <strong>{t($locale, '实战考核中 · 已锁全渠道提示', 'Exam Mode · All Hints Locked')}</strong>
     <p>{t($locale, '对局期间已隐藏 AI 建议、胜率、盘面徽章并锁定顶栏「实时提示」。完整完赛后自动生成考核成绩单；中途切出查看提示将标记为考核中断。', 'Hints, winrate, and badges are hidden during the match. A full report unlocks automatically upon completion.')}</p>
     {#if examCompromised}
      <p class="exam-compromised-note" data-testid="coach-exam-compromised">⚠️ {t($locale, '本局曾中断考核：', 'Exam compromised: ')}{trServer(examCompromiseReason || '中途切换过非考核模式', $locale)}</p>
     {/if}
    </div>
   {:else if mode === 'exam' && ended}
    <div class="coach-exam-report" data-testid="coach-exam-report">
     <div class="exam-rep-head">
      <strong>🎓 {t($locale, '实战考核结业报告', 'Exam Completion Report')}</strong>
      <span class="exam-integrity" class:compromised={!examCleanComplete}>
       {examCleanComplete ? t($locale, '✓ 零提示完赛', '✓ Zero-Hint Clean Run') : t($locale, '⚠️ 考核中断 / 非全程零提示', '⚠️ Exam Compromised')}
      </span>
     </div>
     {#if !examCleanComplete && examCompromiseReason}
      <p class="exam-compromised-note">{trServer(examCompromiseReason, $locale)}</p>
     {/if}
     {#if examReportLoading}
      <p class="coach-loading" role="status">{t($locale, '正在生成整局实战考核报告…', 'Generating full-game exam report…')}</p>
     {:else if examReportError}
      <p class="coach-err" role="alert">{trServer(examReportError, $locale)}</p>
      <button type="button" class="wr-btn" onclick={() => void fetchExamAnalysis(true)}>{t($locale, '重试生成报告', 'Retry Report')}</button>
     {:else if examAnalysis?.overview}
      {@const ov = examAnalysis.overview}
      <div class="exam-kpis">
       <span>{t($locale, '评级', 'Grade')} <b>{ov.grade}{#if ov.ratingScore !== undefined} ({ov.ratingScore.toFixed(0)}){/if}</b></span>
       <span>{t($locale, '吻合', 'Match')} <b>{(ov.aiMatchScore ?? ov.agreementRate).toFixed(1)}</b></span>
       <span>{t($locale, '主选', 'Main #1')} <b>{(ov.mainTop1Rate ?? ov.top1Rate ?? ov.agreementRate).toFixed(1)}%</b></span>
       <span>{t($locale, '恶手/疑问', 'Blund/Mist')} <b>{ov.moveQuality ? `${ov.moveQuality.blunder}/${ov.moveQuality.mistake}` : ov.bigMistakes}</b></span>
      </div>
      <p class="exam-verdict">{trServer(ov.verdict, $locale)}</p>
      <small class="exam-tip">{t($locale, '点击顶栏「赛后评价」可查看完整胜率 K 线与关键转折逐题回放。', 'Open Post-Game Review in the top bar for the full winrate chart and turning points.')}</small>
     {:else}
      <p class="coach-empty">{t($locale, '终局已解锁，点击顶栏「赛后评价」或下方按钮生成考核报告。', 'Match ended. Generate your exam report below.')}</p>
      <button type="button" class="wr-btn" onclick={() => void fetchExamAnalysis()}>{t($locale, '生成考核报告', 'Generate Report')}</button>
     {/if}
    </div>
   {:else if isWinrateMode || (mode === 'winrate' && ended && !!sparkData)}
    <p class="coach-empty" data-testid="coach-spoiler-free-note">
     {#if ended}
      {t($locale, '对局已结束 · 点击走势图任意不可撤回节点回看当时步骤明细。', 'Match ended · Click any node on the winrate curve to inspect move details.')}
     {:else}
      {t($locale, '无剧透模式 · 走完每步自动评估胜率变化，不会提前展示当前回合推荐。', 'Spoiler-free mode · Automatically evaluates winrate changes after each move without revealing hints.')}
     {/if}
    </p>
    {#if !canAuto && !ended && room.you >= 0}
      <div class="coach-warn" role="status">
       当前房间使用 <b>{room.botCompute || 'gpu'}</b> 算力，已暂停自动请求。
       {#if canHint}
        <button
         type="button"
         class="inline-btn"
         onclick={() => {
          lastAutoKey = `${identity}:${mode}:${room.seq}:${coachBudgetMode}:`;
          void fetchHint(true);
         }}
        >
         测当前胜率
        </button>
       {/if}
      </div>
     {/if}

     {#if sparkData}
      <div class="wr-spark-wrap" data-testid="coach-winrate-sparkline">
       <div class="wr-spark-head">
        <span>{isMultiPlayer ? '本局夺冠率走势' : '本局胜率走势'}</span>
        <small data-testid="spark-equilibrium-label">均势 {baseWinLabel} · {history.length} 节点</small>
       </div>
       <svg
        viewBox={`0 0 ${SP_W} ${SP_H}`}
        class="wr-spark-svg"
        role="group"
        aria-label={isMultiPlayer
         ? `本局实时夺冠率走势折线图，均势基线 ${baseWinLabel}，点击任意节点回看明细`
         : `本局实时胜率走势折线图，均势基线 ${baseWinLabel}，点击任意节点回看明细`}
       >
        <line x1={SP_PAD_X} x2={SP_W - SP_PAD_X} y1={sparkData.baseY} y2={sparkData.baseY} stroke="#5d7e92" stroke-width="0.9" stroke-dasharray="3 3" opacity="0.7" />
        <text x={SP_W - SP_PAD_X} y={Math.max(8, sparkData.baseY - 2)} text-anchor="end" font-size="6.5" fill="#4f6d80" opacity="0.9">均势 {baseWinLabel}</text>
        {#if sparkData.hasLine}
         <polygon points={sparkData.area} fill="#2b8c601f" />
         <polyline points={sparkData.poly} fill="none" stroke="#247a53" stroke-width="1.6" stroke-linejoin="round" stroke-linecap="round" />
        {/if}
        {#if sparkData.selectedDot}
         <line
          x1={sparkData.selectedDot.x}
          x2={sparkData.selectedDot.x}
          y1={SP_PAD_Y - 2}
          y2={SP_H - SP_PAD_Y + 2}
          stroke="#285a47"
          stroke-width="0.9"
          stroke-dasharray="2 2"
          opacity="0.75"
          pointer-events="none"
         />
        {/if}
        {#each sparkData.dots as d (d.item.seq)}
         {#if !d.isSelected}
          <g
           class="spark-node"
           role="button"
           tabindex="0"
           aria-pressed="false"
           aria-label={sparkNodeTitle(d.item)}
           data-testid={`spark-node-${d.item.seq}`}
           onclick={() => toggleSelectedHistorySeq(d.item.seq)}
           onkeydown={(e) => handleSparkNodeKeydown(e, d.item.seq)}
          >
           <title>{sparkNodeTitle(d.item)}</title>
           <circle cx={d.x} cy={d.y} r={sparkData.hitR} fill="transparent" />
           <circle
            class="spark-dot"
            cx={d.x}
            cy={d.y}
            r={d.isLast ? 3.1 : 2.3}
            fill={dotFill(d.item)}
            stroke="#fff"
            stroke-width="0.85"
           />
          </g>
         {/if}
        {/each}
        {#if sparkData.selectedDot}
         {@const sd = sparkData.selectedDot}
         <g
          class="spark-node selected"
          role="button"
          tabindex="0"
          aria-pressed="true"
          aria-label={sparkNodeTitle(sd.item)}
          data-testid={`spark-node-${sd.item.seq}`}
          onclick={() => toggleSelectedHistorySeq(sd.item.seq)}
          onkeydown={(e) => handleSparkNodeKeydown(e, sd.item.seq)}
         >
          <title>{sparkNodeTitle(sd.item)}</title>
          <circle cx={sd.x} cy={sd.y} r={sparkData.hitR} fill="transparent" />
          <circle cx={sd.x} cy={sd.y} r="5.3" fill="#285a471f" stroke="#285a47" stroke-width="1.15" />
          <circle
           class="spark-dot"
           cx={sd.x}
           cy={sd.y}
           r="3.5"
           fill={dotFill(sd.item)}
           stroke="#fff"
           stroke-width="1.05"
          />
         </g>
        {/if}
       </svg>
       <div class="wr-spark-foot">
        <span>
         {#if selectedHistoryEntry}
          已选中第 {selectedHistoryIndex + 1}/{history.length} 节点（{selectedHistoryEntry.turnLabel}）
         {:else}
          点击任意圆点回看该不可撤回节点明细
         {/if}
        </span>
       </div>
      </div>

      {#if selectedHistoryEntry}
       {@const histSeq = selectedHistoryEntry.sequenceEval}
       <div
        class={`wr-history-review grade-${histSeq ? histSeq.overallGrade : selectedHistoryEntry.grade}`}
        data-testid="coach-history-review"
        role="region"
        aria-label={`历史节点复盘：${selectedHistoryEntry.turnLabel}`}
       >
        <div class="wr-hist-head">
         <div class="wr-hist-title">
          <strong>回看 · {selectedHistoryEntry.turnLabel}</strong>
          <small>第 {selectedHistoryIndex + 1}/{history.length} 节点</small>
         </div>
         <div class="wr-hist-nav">
          <button
           type="button"
           class="wr-hist-icon-btn"
           data-testid="history-review-prev"
           aria-label="查看上一个历史节点"
           title="上一个历史节点"
           disabled={selectedHistoryIndex <= 0}
           onclick={() => stepSelectedHistory(-1)}
          >
           ‹
          </button>
          <button
           type="button"
           class="wr-hist-icon-btn"
           data-testid="history-review-next"
           aria-label="查看下一个历史节点"
           title="下一个历史节点"
           disabled={selectedHistoryIndex >= history.length - 1}
           onclick={() => stepSelectedHistory(1)}
          >
           ›
          </button>
          <button
           type="button"
           class="wr-hist-icon-btn"
           data-testid="history-review-close"
           aria-label="关闭历史节点回看"
           title="关闭"
           onclick={() => setSelectedHistorySeq(null)}
          >
           ×
          </button>
         </div>
        </div>

        {#if histSeq}
         <div class="wr-delta-top">
          <span class="wr-grade">{gradeLabel(histSeq.overallGrade)}</span>
          {#if histSeq.totalDelta !== null}
           <em class="wr-num" class:pos={histSeq.totalDelta >= 0} class:neg={histSeq.totalDelta < 0}>
            {fmtDelta(histSeq.totalDelta)}
           </em>
          {/if}
         </div>
         <p class="wr-hist-meta">
          共 {histSeq.stepCount} 步 · {histSeq.triggerReason}
          {#if selectedHistoryIndex < Math.max(0, history.length - 30)}
           <span> · 更早节点</span>
          {/if}
         </p>
         <p class="wr-pair">
          {#if histSeq.startWinrate !== null && histSeq.endWinrate !== null}
           {isMultiPlayer ? '夺冠' : '总胜率'} {histSeq.startWinrate.toFixed(1)}% &thinsp;→&thinsp; <b>{histSeq.endWinrate.toFixed(1)}%</b>{#if histSeq.totalDelta !== null}&thinsp;({fmtDelta(histSeq.totalDelta)}){/if}
          {:else}
           {isMultiPlayer ? '夺冠' : '胜率'} <b>{selectedHistoryEntry.nextWinrate.toFixed(1)}%</b>
          {/if}
         </p>
         {#if isMultiPlayer && histSeq.startExpectedRank !== null && histSeq.endExpectedRank !== null}
          <p class="wr-rank">预计第 {histSeq.startExpectedRank.toFixed(2)} &thinsp;→&thinsp; <b>{histSeq.endExpectedRank.toFixed(2)}</b> 名</p>
         {:else if isMultiPlayer && histSeq.endExpectedRank !== null}
          <p class="wr-rank">预计第 <b>{histSeq.endExpectedRank.toFixed(2)}</b> 名</p>
         {/if}
         {#if histSeq.headNote}
          <p class="wr-head-note">{histSeq.headNote}</p>
         {/if}
         {#if histSeq.agreementPct !== null}
          <p class="wr-agree" data-testid="history-review-agreement">
           AI 吻合度 <b>{histSeq.agreementPct}%</b>（{histSeq.top1Count}/{histSeq.evaluatedStepCount} 一选{#if (histSeq.unmatchedStepCount || 0) > 0}，{histSeq.unmatchedStepCount} 步未比对{/if}）
          </p>
         {:else if histSeq.evaluatedStepCount > 0}
          <p class="wr-agree" data-testid="history-review-agreement">
           Top-K 外（{histSeq.top1Count}/{histSeq.evaluatedStepCount} 一选{#if (histSeq.unmatchedStepCount || 0) > 0}，{histSeq.unmatchedStepCount} 步未比对{/if}）
          </p>
         {:else if (histSeq.unmatchedStepCount || 0) > 0}
          <p class="wr-agree" data-testid="history-review-agreement">已记录 {histSeq.stepCount} 步（暂未比对候选）</p>
         {/if}
         {#if histSeq.steps.length > 0}
          <ol class="seq-step-list" data-testid="history-review-steps">
           {#each histSeq.steps as step, si (`hist-${histSeq.endSeq}-${step.seqAfter}-${si}`)}
            <li class="seq-step-item">
             <span class="seq-step-main">
              <b>步 {si + 1}</b>：{step.moveSummary}
             </span>
             <span class="seq-step-meta">
              {#if step.grade === 'top1'}
               <em class="pos">✨ 一选 100%</em>
              {:else if step.agreementScore !== null}
               <em>吻合 {step.agreementScore}%</em>
              {:else if step.outsideTopK}
               <em>Top-K 外</em>
              {:else}
               <em>未比对</em>
              {/if}
              {#if step.evalMode === 'search' && step.searchWinPct !== null && step.searchWinPct !== undefined}
               <em> · 搜索 {step.searchWinPct.toFixed(1)}%</em>
              {/if}
              {#if step.stepDelta !== null}
               <em class:pos={step.stepDelta >= 0} class:neg={step.stepDelta < 0}> · {fmtDelta(step.stepDelta)}</em>
              {/if}
             </span>
             {#if step.grade !== 'top1' && step.top1Label}
              <span class="seq-step-alt">AI 首选：{step.top1Label}</span>
             {/if}
            </li>
           {/each}
          </ol>
         {/if}
        {:else}
         <div class="wr-delta-top">
          <span class="wr-grade">{gradeLabel(selectedHistoryEntry.grade)}</span>
          {#if selectedHistoryEntry.delta !== null}
           <em class="wr-num" class:pos={selectedHistoryEntry.delta >= 0} class:neg={selectedHistoryEntry.delta < 0}>
            {fmtDelta(selectedHistoryEntry.delta)}
           </em>
          {/if}
         </div>
         <p class="wr-move">{selectedHistoryEntry.moveSummary}</p>
         <p class="wr-pair">
          {#if selectedHistoryEntry.prevWinrate !== null}
           {isMultiPlayer ? '夺冠' : '胜率'} {selectedHistoryEntry.prevWinrate.toFixed(1)}% &thinsp;→&thinsp; <b>{selectedHistoryEntry.nextWinrate.toFixed(1)}%</b>{#if selectedHistoryEntry.delta !== null}&thinsp;({fmtDelta(selectedHistoryEntry.delta)}){/if}
          {:else}
           {isMultiPlayer ? '夺冠' : '胜率'} <b>{selectedHistoryEntry.nextWinrate.toFixed(1)}%</b>
          {/if}
         </p>
         {#if selectedHistoryEntry.topLabel && selectedHistoryEntry.grade !== 'top1'}
          <p class="wr-alt">当时 AI 首选：{selectedHistoryEntry.topLabel}</p>
         {/if}
        {/if}

        {#if onReplay}
         <div class="wr-actions">
          <button
           type="button"
           class="wr-btn"
           data-testid="history-review-jump"
           disabled={busy}
           title="临时回放该节点开始时的盘面（随时可回到最新局面）"
           onclick={() => onReplay(Math.max(0, histSeq ? histSeq.anchorSeq : selectedHistoryEntry.seq))}
          >
           ⏪ 查看当时盘面
          </button>
          {#if replaying && onExitReplay}
           <button
            type="button"
            class="wr-btn"
            data-testid="history-review-exit-replay"
            disabled={busy}
            onclick={onExitReplay}
           >
            回到最新
           </button>
          {/if}
         </div>
        {/if}
       </div>
      {/if}
     {/if}
    {:else}
     {#if mode === 'coach' && !canAuto && !ended && room.you >= 0}
      <div class="coach-warn" role="status">
       当前房间使用 <b>{room.botCompute || 'gpu'}</b> 算力，已暂停自动请求。如需提示请手动点击「请教教练」。
      </div>
     {/if}

     {#if loading}
      <p class="coach-loading" role="status">Arkos 教练正在评估当前局面…</p>
     {/if}
     {#if error}
      <p class="coach-err" role="alert">{error}</p>
     {/if}

     {#if hint}
      {#if stale}
       <div class="coach-stale" role="status">
        <span>局面已推进，提示已过期。</span>
        {#if canHint}
         <button
          type="button"
          disabled={loading}
          onclick={() => {
           lastAutoKey = `${identity}:${mode}:${room.seq}:${coachBudgetMode}:${mode === 'coach' && coachBudgetMode === 'room' ? room.botBudget || '' : ''}`;
           void fetchHint(false);
          }}
         >
          获取当前提示
         </button>
        {/if}
       </div>
      {:else if recs.length > 0}
       <div class="coach-meta">回合 {hint.turn} · 事件 {hint.seq} · {hint.method}</div>
       {#each hint.warnings || [] as w}
        <p class="coach-warn">{w}</p>
       {/each}
       <div class="coach-recs">
        {#each recs as rec, i (`${i}-${rec.label}`)}
         {@const meta = recMetas[i]}
         {@const cm = candMetas[i]}
         {@const priorPct = cm?.priorProbPct ?? meta.policyProbPct}
         {@const ids = extractCardIds(rec.label)}
         {@const fill = meterWidths[i] ?? 0}
         <article
          class="coach-rec"
          class:top1={i === 0}
          onmouseenter={() => onHighlight(recHighlight(rec))}
          onmouseleave={() => onHighlight(null)}
          onfocusin={() => onHighlight(recHighlight(rec))}
          onfocusout={() => onHighlight(null)}
         >
          <div class="rec-head">
           <span class="rec-rank" class:top1={i === 0} class:alt={i === 1}>{trServer(rankTag(i), $locale)}</span>
           <strong class="rec-label">{trServer(rec.label, $locale)}</strong>
           <span class="rec-badges">
            {#if cm?.searched && (cm.searchWinPct !== null || cm.searchQ !== null)}
             <em class="rec-search">{isMultiPlayer ? t($locale, '搜索夺冠率', 'Search 1st') : t($locale, '搜索胜率', 'Search Win')} {cm.searchWinPct !== null ? `${cm.searchWinPct.toFixed(1)}%` : '—'}{#if cm.searchQ !== null} (Q {fmtSigned(cm.searchQ, 2)}){/if}</em>
            {/if}
            {#if priorPct !== null}
             <em class="rec-prob">{cm?.searched ? t($locale, '先验策略 ', 'Prior ') : ''}{priorPct.toFixed(1)}%</em>
            {/if}
            {#if isMultiPlayer && (meta.winPct !== null || meta.expRank !== null)}
             <em class="rec-rank-meta">{meta.winPct !== null ? `${t($locale, '夺冠', '1st')} ${meta.winPct.toFixed(1)}%` : ''}{meta.winPct !== null && meta.expRank !== null ? ' · ' : ''}{meta.expRank !== null ? t($locale, `预计第 ${meta.expRank.toFixed(2)} 名`, `Exp #${meta.expRank.toFixed(2)}`) : ''}</em>
            {/if}
            <em class="rec-score">{t($locale, '估值', 'Score')} {formatScore(rec.score)}</em>
           </span>
          </div>
         <div class="rec-meter" aria-hidden="true">
          <div class="rec-meter-fill" class:alt={i === 1} class:muted={i >= 2} style={`width:${fill.toFixed(1)}%`}></div>
         </div>
         {#if ids.length}
          <div class="rec-cards">
           {#each ids as cid (cid)}
            {@const card = resolveCard(cid)}
            {#if card}
             <span class="rec-chip" use:cardHover={card}>#{card.id} {card.name}</span>
            {/if}
           {/each}
          </div>
         {/if}
         {#if rec.reasons?.length}
          <ul class="rec-reasons">
           {#each rec.reasons as r}
            <li>{r}</li>
           {/each}
          </ul>
         {/if}
        </article>
       {/each}
      </div>
     {:else}
      <p class="coach-empty">
       {hint.needsUndo
        ? '当前无法支付毒费。请使用回合修订入口，重新选择带毒行动卡以清除毒液，或保留足够钱币支付毒费。'
        : '当前局面没有可展示的建议。'}
      </p>
     {/if}
    {:else if !loading && !error}
     <p class="coach-empty">
      {replaying
       ? '回放中可参考上方回放教练条；回到最新局面后可请教教练。'
       : canHint
        ? '点击「请教教练」查看 Arkos 推荐排序、概率条与桌面高亮。'
        : '轮到你作出决策时，教练会在此提供建议。'}
     </p>
    {/if}
   {/if}
  </div>
 {/if}
</section>

<style>
 .coach-panel{background:#f5f5ef;border:1px solid #c5cdb9;border-radius:6px;color:#345449;font-size:12px;max-width:100%;box-sizing:border-box;overflow:hidden}
 .coach-head{position:static;display:flex;flex-direction:column;gap:5px;height:auto;min-height:0;padding:7px 8px;background:#e7ede4;border-bottom:1px solid #c9d5c5;box-sizing:border-box}
 .coach-title-row{display:flex;align-items:center;justify-content:space-between;gap:6px}
 .coach-title-row strong{font-size:12px;color:#214235;line-height:1.25}
 .coach-controls{display:flex;flex-direction:column;gap:4px;min-width:0}
 .coach-mode-group{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:3px;min-width:0}
 .coach-mode-group button{padding:2px 4px;font-size:10.5px;white-space:nowrap}
 .coach-budget-row{display:flex;align-items:center;gap:4px;min-width:0}
 .coach-budget-lbl{font-size:10px;color:#4a5e51;font-weight:600;white-space:nowrap;flex:none}
 .coach-budget-select{flex:1 1 auto;min-width:0;width:100%;height:22px;padding:0 4px;border:1px solid #8aab9c;border-radius:4px;background:#fffdf5;color:#2c4d3e;font:inherit;font-size:10px;box-sizing:border-box}
 .coach-action-row{display:flex;flex-wrap:wrap;gap:4px;align-items:center;min-width:0}
 .coach-action-row button{flex:1 1 auto;white-space:nowrap}
 .coach-panel button{min-height:24px;padding:2px 6px;border:1px solid #8aab9c;border-radius:4px;background:#edf2e4;color:#345449;font:inherit;font-size:11px;line-height:1.25;cursor:pointer;box-sizing:border-box}
 .coach-panel button:hover:not(:disabled){background:#e0ebd5}
 .coach-panel button:disabled{opacity:.5;cursor:default}
 .coach-mode-group button.active,.coach-toggle-btn.active{background:#285a47;border-color:#285a47;color:#fff;font-weight:600}
 .coach-ask-btn{background:#467d70;border-color:#3a6b5f;color:#fff;font-weight:600}
 .coach-ask-btn:hover:not(:disabled){background:#3a6b5f}
 .coach-collapse-btn{font-size:10.5px;padding:1px 6px;min-height:22px;flex:none}
 .coach-body{display:flex;flex-direction:column;gap:6px;padding:7px 8px;min-width:0}
 .coach-win-pill{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:2px 8px;padding:4px 7px;background:#e7f1f4;border:1px solid #96b4c0;border-radius:4px;font-size:11px;color:#2e6f8e;font-variant-numeric:tabular-nums;min-width:0}
 .coach-win-pill b{color:#1d4e66}
 .coach-vobs-sub{font-size:9.5px;color:#4f6d80}
 .coach-vobs-line{flex:1 1 100%;display:flex;flex-wrap:wrap;gap:1px 4px;font-size:10px;color:#355645;border-top:1px dashed #b4ccd6;padding-top:2px;margin-top:1px;overflow-wrap:anywhere}
 .coach-vobs-line b.pos{color:#1c7b4d}.coach-vobs-line b.neg{color:#9b3727}
 .coach-hint-meta{display:flex;flex-direction:column;gap:3px;min-width:0;max-width:100%}
 .meta-pill{display:block;padding:2px 6px;border-radius:4px;font-size:10px;line-height:1.3;overflow-wrap:anywhere;font-variant-numeric:tabular-nums}
 .meta-model{background:#e3efe7;border:1px solid #b1cab9;color:#1f4b39;font-weight:600}
 .meta-sub-row{display:flex;flex-wrap:wrap;gap:3px;min-width:0}
 .meta-chip{padding:1px 5px;border-radius:999px;background:#edf2e4;border:1px solid #c6d5be;color:#3e584a;font-size:9.5px;line-height:1.3;font-variant-numeric:tabular-nums;overflow-wrap:anywhere}
 .meta-chip.searched{background:#e2eef4;border-color:#96b8c8;color:#1e536d;font-weight:600}
 .meta-fallback{padding:3px 6px;border-radius:4px;background:#f7edd4;border:1px solid #dec487;color:#7c5b28;font-size:10px;line-height:1.35;overflow-wrap:anywhere}
 .meta-chip.belief{background:#f1eaf8;border-color:#c2aed9;color:#513275;font-weight:600}
 .meta-chip.cpu-lock{background:#f7edd4;border-color:#dec487;color:#7c5b28;font-weight:600}
 .wr-head-note{margin:0;font-size:10px;color:#7c5b28}
 .coach-engine-note{font-size:10px;color:#617568;line-height:1.25}
 .pos{color:#1c7b4d}.neg{color:#9b3727}
 .coach-thinking{margin:0;padding:4px 7px;border-radius:4px;background:#e5edda;font-size:11px;color:#285a47}
 .wr-delta-card{display:flex;flex-direction:column;gap:3px;padding:6px 8px;border-radius:5px;border:1px solid #c5cdb9;border-left-width:3px;background:#fffdf5;font-size:11.5px;line-height:1.35;font-variant-numeric:tabular-nums}
 .wr-delta-card.grade-top1{background:#e1f1e6;border-left-color:#1f8a58;color:#1a5a3a}
 .wr-delta-card.grade-good{background:#e5f0f4;border-left-color:#2e6f8e;color:#204f66}
 .wr-delta-card.grade-steady{background:#eef3ea;border-left-color:#5c846e;color:#2c4d3e}
 .wr-delta-card.grade-inaccurate{background:#f7edd4;border-left-color:#c88d2c;color:#7c5b28}
 .wr-delta-card.grade-blunder{background:#f6e2dc;border-left-color:#c44636;color:#9b3727}
 .wr-delta-top{display:flex;align-items:center;justify-content:space-between;gap:6px}
 .wr-grade{font-weight:700}
 .wr-num{font-style:normal;font-weight:800;font-size:12px}
 .wr-move,.wr-pair,.wr-alt,.wr-rank,.wr-agree{margin:0;font-size:11px;overflow-wrap:anywhere}
 .wr-rank{color:#355645;font-size:10.5px}
 .wr-agree{color:#204f66;font-size:10.5px}
 .seq-active-card{display:flex;flex-direction:column;gap:2px;padding:5px 7px;border-radius:5px;border:1px dashed #8aab9c;background:#f3f7ef;color:#2c4d3e;font-size:10.5px;line-height:1.35;font-variant-numeric:tabular-nums;overflow-wrap:anywhere}
 .seq-active-card small{font-size:9.5px;color:#5a7062}
 .seq-step-list{margin:3px 0 0;padding:4px 6px 4px 18px;border-radius:4px;background:rgba(255,253,242,.82);border:1px solid #d4dfcd;display:flex;flex-direction:column;gap:4px;font-size:10.5px;line-height:1.35}
 .seq-step-item{display:flex;flex-direction:column;gap:1px;overflow-wrap:anywhere}
 .seq-step-meta{font-size:10px;color:#4a5e51}
 .seq-step-meta em{font-style:normal;font-weight:600}
 .seq-step-alt{font-size:10px;color:#7c5b28}
 .rec-rank-meta{background:#eef3ea;color:#2c4d3e;font-weight:600}
 .wr-alt{padding:3px 5px;border-radius:4px;background:rgba(255,253,242,.78);color:#214235;font-weight:600}
 .wr-actions{display:flex;flex-wrap:wrap;gap:4px;margin-top:2px}
 .wr-btn{flex:1 1 auto;background:#fffdf2!important;font-size:10.5px!important}
 .wr-spark-wrap{padding:5px 6px;background:#fcfdf7;border:1px solid #cad6c2;border-radius:5px}
 .wr-spark-head{display:flex;align-items:center;justify-content:space-between;font-size:10.5px;color:#4a5e51;margin-bottom:2px;font-weight:600}
 .wr-spark-head small{font-weight:500;color:#657766;font-variant-numeric:tabular-nums}
 .wr-spark-svg{display:block;width:100%;height:auto;overflow:visible}
 .spark-node{cursor:pointer;outline:none}
 .spark-node .spark-dot{transition:r .12s ease,filter .12s ease}
 .spark-node:hover .spark-dot,.spark-node:focus-visible .spark-dot{filter:drop-shadow(0 0 1.8px rgba(40,90,71,.65))}
 .wr-spark-foot{margin-top:2px;font-size:9.5px;color:#5a7062;line-height:1.3;overflow-wrap:anywhere}
 .wr-history-review{display:flex;flex-direction:column;gap:3px;padding:6px 8px;border-radius:5px;border:1px solid #96b4a6;border-left-width:3px;background:#fffdf5;font-size:11.5px;line-height:1.35;font-variant-numeric:tabular-nums;box-shadow:0 2px 6px rgba(33,66,53,.09)}
 .wr-history-review.grade-top1{background:#e1f1e6;border-left-color:#1f8a58;color:#1a5a3a}
 .wr-history-review.grade-good{background:#e5f0f4;border-left-color:#2e6f8e;color:#204f66}
 .wr-history-review.grade-steady{background:#eef3ea;border-left-color:#5c846e;color:#2c4d3e}
 .wr-history-review.grade-inaccurate{background:#f7edd4;border-left-color:#c88d2c;color:#7c5b28}
 .wr-history-review.grade-blunder{background:#f6e2dc;border-left-color:#c44636;color:#9b3727}
 .wr-hist-head{display:flex;align-items:center;justify-content:space-between;gap:4px;padding-bottom:3px;border-bottom:1px dashed rgba(90,112,98,.32)}
 .wr-hist-title{display:flex;flex-direction:column;gap:1px;min-width:0}
 .wr-hist-title strong{font-size:11px;color:#1f4235;white-space:nowrap}
 .wr-hist-title small{font-size:9.5px;color:#5a7062;font-weight:500;white-space:nowrap}
 .wr-hist-nav{display:flex;align-items:center;gap:2px;flex:none}
 .wr-hist-icon-btn{min-height:20px!important;min-width:20px;padding:0 5px!important;font-size:11.5px!important;line-height:1!important;background:#fffdf2!important}
 .wr-hist-meta{margin:0;font-size:10px;color:#4a5e51;overflow-wrap:anywhere}
 .coach-feedback{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:6px;padding:6px 8px;border-radius:5px;border:1px solid #c5cdb9;border-left-width:3px;font-size:11.5px;line-height:1.35}
 .coach-feedback.kind-top1{background:#e1f1e6;border-left-color:#1f8a58;color:#1a5a3a}
 .coach-feedback.kind-good{background:#e5f0f4;border-left-color:#2e6f8e;color:#204f66}
 .coach-feedback.kind-diverge{background:#f7edd4;border-left-color:#c88d2c;color:#7c5b28}
 .fb-copy{display:flex;flex-direction:column;gap:1px;min-width:0;flex:1}
 .fb-undo{flex:none;background:#fffdf2!important;border-color:#8aab9c!important;font-weight:600}
 .coach-exam{padding:8px 9px;background:#f7edd4;border:1px solid #d6c9a5;border-radius:5px;color:#7c5b28}
 .coach-exam strong{display:block;margin-bottom:2px}
 .coach-exam p{margin:0;font-size:11.5px;line-height:1.4}
 .exam-compromised-note{margin:4px 0 0!important;padding:3px 6px;border-radius:4px;background:#f6e2dc;border:1px solid #dfb0a5;color:#9b3727;font-size:10.5px!important;font-weight:600}
 .coach-exam-report{display:flex;flex-direction:column;gap:5px;padding:8px 9px;background:#eef5ec;border:1px solid #96b4a6;border-radius:5px;color:#214235;font-size:11.5px;line-height:1.4}
 .exam-rep-head{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:4px}
 .exam-integrity{padding:1px 6px;border-radius:999px;background:#daf0e2;color:#1a6741;font-size:10px;font-weight:700}
 .exam-integrity.compromised{background:#f6e2dc;color:#9b3727}
 .exam-kpis{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:4px;font-size:11px;font-variant-numeric:tabular-nums}
 .exam-kpis span{padding:3px 6px;border-radius:4px;background:#fffdf5;border:1px solid #cbd7c4;display:flex;justify-content:space-between;gap:4px}
 .exam-verdict{margin:0;font-size:11px;color:#334a3f}
 .exam-tip{font-size:10px;color:#5a7062}
 .coach-warn{margin:0;padding:5px 7px;background:#f7edd4;border:1px solid #dec487;border-radius:4px;color:#7c5b28;font-size:11px;line-height:1.4}
 .inline-btn{margin-top:4px;display:inline-block}
 .coach-loading{margin:0;padding:6px 7px;background:#edf2e4;border-radius:4px;color:#214235;font-size:11.5px}
 .coach-err{margin:0;padding:6px 7px;background:#f6e2dc;border:1px solid #dfb0a5;border-radius:4px;color:#993f27;font-size:11.5px;overflow-wrap:anywhere}
 .coach-stale{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:6px;padding:6px 8px;background:#f7edd4;border-radius:4px;color:#7c5b28;font-size:11.5px}
 .coach-meta{font-size:10.5px;color:#617568;font-variant-numeric:tabular-nums}
 .coach-recs{display:flex;flex-direction:column;gap:6px}
 .coach-rec{display:flex;flex-direction:column;gap:4px;padding:7px 8px;background:#fffdf5;border:1px solid #c8cfc2;border-radius:5px;transition:border-color .12s ease}
 .coach-rec:hover{border-color:#5c846e;background:#f5f9f3}
 .coach-rec.top1{background:#e4eee4;border-color:#5c846e;box-shadow:inset 3px 0 #467d70}
 .rec-head{display:flex;flex-wrap:wrap;align-items:baseline;gap:5px}
 .rec-rank{font-size:10px;font-weight:700;padding:1px 5px;border-radius:999px;background:#edf2e4;border:1px solid #c6d5be;color:#345449;white-space:nowrap}
 .rec-rank.top1{background:#285a47;border-color:#285a47;color:#fff}
 .rec-rank.alt{background:#e7f1f4;border-color:#96b4c0;color:#2e6f8e}
 .rec-label{font-size:12px;color:#1d3b2f;min-width:0;flex:1;overflow-wrap:anywhere}
 .rec-badges{display:inline-flex;flex-wrap:wrap;gap:3px 4px;font-size:10px;font-variant-numeric:tabular-nums;max-width:100%}
 .rec-badges em{font-style:normal;padding:0 5px;border-radius:999px;overflow-wrap:anywhere}
 .rec-search{background:#dff0e6;color:#185a39;font-weight:700}
 .rec-prob{background:#e7f1f4;color:#2e6f8e;font-weight:600}
 .rec-score{background:#edf3e5;color:#1f3f32;font-weight:600}
 .rec-meter{height:5px;border-radius:999px;background:rgba(70,99,93,.14);overflow:hidden}
 .rec-meter-fill{height:100%;border-radius:999px;background:#467d70;transition:width .24s ease}
 .rec-meter-fill.alt{background:#3d7893}
 .rec-meter-fill.muted{background:#9aa89b}
 .rec-cards{display:flex;flex-wrap:wrap;gap:4px}
 .rec-chip{padding:1px 6px;border-radius:999px;border:1px solid #96ab99;background:#edf3e5;font-size:10.5px;color:#2c4d3e;cursor:help}
 .rec-reasons{margin:0;padding-left:16px;font-size:11px;color:#3a5044;line-height:1.4}
 .coach-empty{margin:0;padding:4px 2px;color:#617568;font-size:11px;line-height:1.4}
 @media(max-width:720px){
  .coach-panel button{min-height:32px}
  .wr-hist-icon-btn{min-height:28px!important;min-width:28px}
 }
</style>
