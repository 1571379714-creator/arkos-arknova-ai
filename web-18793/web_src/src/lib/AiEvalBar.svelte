<script lang="ts">
 import { aiCoachState } from './ai-coach-store.svelte';
 import { computeTempoDiagnosis, extractRootWinrate, formatWinrateMetric } from './ai-coach-utils';
 import type { State } from './types';
 import { locale, t, trServer } from './i18n';

 interface Props {
  state?: State | null;
  you?: number;
 }

 let { state = null, you = -1 }: Props = $props();

 const tempo = $derived(computeTempoDiagnosis(state, you));
 const nPlayers = $derived(state?.players?.length || aiCoachState.lastHintMeta?.nPlayers || 2);
 const baseWinPct = $derived(100 / Math.max(2, nPlayers));
 const advPct = $derived.by(() => {
  if (!tempo) return 50;
  return Math.max(8, Math.min(92, Math.round(50 + tempo.scoreDiff * 2.2)));
 });
 const breakPct = $derived.by(() => {
  if (!tempo || tempo.breakLimit <= 0) return 0;
  return Math.max(0, Math.min(100, Math.round((tempo.breakProgress / tempo.breakLimit) * 100)));
 });

 const latestWinInfo = $derived.by(() => {
  if (aiCoachState.coachMode === 'exam' && state?.phase !== 'ended') return null;
  const seqEval = aiCoachState.lastSequenceEval;
  const deltaItem = aiCoachState.lastWinrateDelta;
  const silent = aiCoachState.silentPreHint;
  const live = aiCoachState.liveHint;
  const lastVObs = aiCoachState.lastVObs;
  const lastMeta = aiCoachState.lastHintMeta;
  const silentRoot = silent ? extractRootWinrate(silent.hint) : null;
  const liveRoot = live ? extractRootWinrate(live) : null;
  const fallbackMgn =
   typeof lastVObs?.v_mgn_mean === 'number' && Number.isFinite(lastVObs.v_mgn_mean)
    ? lastVObs.v_mgn_mean
    : null;
  const fallbackRank =
   typeof lastMeta?.expectedRank === 'number' && Number.isFinite(lastMeta.expectedRank)
    ? lastMeta.expectedRank
    : null;

  if (
   aiCoachState.coachMode !== 'winrate' &&
   live &&
   liveRoot?.searched &&
   liveRoot.rootSearchWinPct !== null &&
   (!silent || live.seq >= silent.seq)
  ) {
   return {
    winrate: liveRoot.rootSearchWinPct,
    delta: null,
    expectedRank: liveRoot.expectedRank ?? fallbackRank,
    vMgnMean: liveRoot.vMgnMean ?? fallbackMgn,
    isSearch: true,
   };
  }
  if (silent?.winrate !== null && silent?.winrate !== undefined) {
   const showSeqDelta =
    seqEval &&
    seqEval.totalDelta !== null &&
    seqEval.endWinrate !== null &&
    Math.abs(seqEval.endWinrate - silent.winrate) < 0.05
     ? seqEval.totalDelta
     : null;
   const showDelta =
    showSeqDelta ??
    (deltaItem &&
    deltaItem.delta !== null &&
    Math.abs(deltaItem.nextWinrate - silent.winrate) < 0.05
     ? deltaItem.delta
     : null);
   return {
    winrate: silent.winrate,
    delta: showDelta,
    expectedRank: silent.expectedRank ?? silentRoot?.expectedRank ?? fallbackRank,
    vMgnMean: silentRoot?.vMgnMean ?? fallbackMgn,
   };
  }
  if (seqEval && seqEval.endWinrate !== null) {
   return {
    winrate: seqEval.endWinrate,
    delta: seqEval.totalDelta,
    expectedRank: seqEval.endExpectedRank ?? fallbackRank,
    vMgnMean: silentRoot?.vMgnMean ?? liveRoot?.vMgnMean ?? fallbackMgn,
   };
  }
  if (deltaItem) {
   return {
    winrate: deltaItem.nextWinrate,
    delta: deltaItem.delta,
    expectedRank: silentRoot?.expectedRank ?? liveRoot?.expectedRank ?? fallbackRank,
    vMgnMean: silentRoot?.vMgnMean ?? liveRoot?.vMgnMean ?? fallbackMgn,
   };
  }
  if (liveRoot && liveRoot.winrate !== null) {
   return {
    winrate: liveRoot.winrate,
    delta: null,
    expectedRank: liveRoot.expectedRank ?? fallbackRank,
    vMgnMean: liveRoot.vMgnMean ?? fallbackMgn,
   };
  }
  if (typeof lastVObs?.winrate === 'number' && Number.isFinite(lastVObs.winrate)) {
   const pct = lastVObs.winrate <= 1 && lastVObs.winrate >= 0 ? lastVObs.winrate * 100 : lastVObs.winrate;
   return { winrate: pct, delta: null, expectedRank: fallbackRank, vMgnMean: fallbackMgn };
  }
  if (fallbackMgn !== null || fallbackRank !== null) {
   return { winrate: null, delta: null, expectedRank: fallbackRank, vMgnMean: fallbackMgn };
  }
  return null;
 });

 function fmtDelta(val: number): string {
  return `${val >= 0 ? '+' : ''}${val.toFixed(1)}%`;
 }

 function fmtSigned(val: number, digits = 1): string {
  return `${val >= 0 ? '+' : ''}${val.toFixed(digits)}`;
 }
</script>

{#if tempo}
 <div class="ai-eval-strip" data-testid="ai-eval-bar" aria-label={t($locale, '实时局势评估', 'Live Position Evaluation')}>
  <div class="ai-eval-top">
   <span class="ai-stage-tag">{trServer(tempo.stage, $locale)}</span>
   <span
    class="ai-diff-tag"
    class:lead={tempo.scoreDiff > 0}
    class:trail={tempo.scoreDiff < 0}
    class:even={tempo.scoreDiff === 0}
   >
    {trServer(tempo.diffText, $locale)}
   </span>
   <span class="ai-break-tag">
    {#if tempo.breakLimit > 0}
     {#if tempo.breakLeft === 0}
      {t($locale, '即将休息', 'Break imminent')}
     {:else}
      {t($locale, `距休息 ${tempo.breakLeft} 格`, `Break in ${tempo.breakLeft}`)}
     {/if}
    {:else}
     —
    {/if}
   </span>
  </div>
  {#if latestWinInfo}
   <div
    class="ai-eval-winrow"
    data-testid="ai-eval-winrate"
    title={t($locale, `${nPlayers}人局均势 ${baseWinPct.toFixed(1)}%`, `${nPlayers}P even baseline ${baseWinPct.toFixed(1)}%`)}
   >
    {#if latestWinInfo.winrate !== null}
     <span>{#if latestWinInfo.isSearch}<em class="ai-eval-search-tag" title={t($locale, 'MacroSearch 深度搜索估值', 'MacroSearch evaluation')}>🔍 {t($locale, '搜索', 'Search')}</em> {/if}<b>{trServer(formatWinrateMetric(latestWinInfo.winrate, nPlayers, latestWinInfo.expectedRank), $locale)}</b></span>
    {/if}
    {#if latestWinInfo.delta !== null}
     <em class:lead={latestWinInfo.delta >= 0} class:trail={latestWinInfo.delta < 0}> ({fmtDelta(latestWinInfo.delta)})</em>
    {/if}
    {#if latestWinInfo.vMgnMean !== null}
     <span class="ai-eval-margin">
      {#if latestWinInfo.winrate !== null}· {/if}{t($locale, '预计 ', 'Est. ')}<b class:lead={latestWinInfo.vMgnMean >= 0} class:trail={latestWinInfo.vMgnMean < 0}>{fmtSigned(latestWinInfo.vMgnMean, 1)}</b>{t($locale, ' 分', ' VP')}
     </span>
    {/if}
   </div>
  {/if}
  <div class="ai-eval-bars">
   <div
    class="ai-tug-track"
    role="meter"
    aria-label={t($locale, '100分制分差优势条', 'Score difference meter')}
    aria-valuemin={0}
    aria-valuemax={100}
    aria-valuenow={advPct}
   >
    <div class="ai-tug-fill" class:lead={tempo.scoreDiff >= 0} class:trail={tempo.scoreDiff < 0} style={`width:${advPct}%`}></div>
    <span class="ai-tug-mid" aria-hidden="true"></span>
   </div>
   {#if tempo.breakLimit > 0}
    <div class="ai-break-mini" title={t($locale, `休息推进 ${tempo.breakProgress}/${tempo.breakLimit}`, `Break track ${tempo.breakProgress}/${tempo.breakLimit}`)}>
     <div class="ai-break-fill" style={`width:${breakPct}%`}></div>
    </div>
   {/if}
  </div>
 </div>
{/if}

<style>
 .ai-eval-strip{display:flex;flex-direction:column;gap:4px;padding:6px 9px;background:#f5f2e8;border:1px solid #c5cdb9;border-radius:6px;color:#2e4439;font-size:11.5px;font-variant-numeric:tabular-nums;max-width:100%;box-sizing:border-box}
 .ai-eval-top{display:flex;flex-wrap:wrap;align-items:center;gap:4px 6px;justify-content:space-between}
 .ai-stage-tag{padding:1px 6px;border-radius:999px;background:#e5edda;border:1px solid #a9bda5;color:#214235;font-weight:700;font-size:10.5px}
 .ai-diff-tag{font-weight:700;font-size:11.5px}
 .ai-diff-tag.lead,.lead{color:#1c7b4d}
 .ai-diff-tag.trail,.trail{color:#9b3727}
 .ai-diff-tag.even{color:#526458}
 .ai-break-tag{color:#617568;font-size:10.5px;margin-left:auto}
 .ai-eval-winrow{display:flex;flex-wrap:wrap;align-items:center;gap:2px 4px;font-size:11px;color:#2e6f8e}
 .ai-eval-winrow b{color:#1d4e66}
 .ai-eval-winrow em{font-style:normal;font-weight:700}
 .ai-eval-search-tag{display:inline-flex;align-items:center;padding:0 4px;border-radius:3px;background:#dceff2;border:1px solid #89b7c4;color:#1b4f5c;font-size:10px;line-height:1.4}
 .ai-eval-margin{color:#415b4d}
 .ai-eval-margin b.lead{color:#1c7b4d}
 .ai-eval-margin b.trail{color:#9b3727}
 .ai-eval-bars{display:flex;align-items:center;gap:6px}
 .ai-tug-track{position:relative;flex:1;height:6px;border-radius:999px;background:#e6dcd6;overflow:hidden;border:1px solid rgba(82,100,88,.18)}
 .ai-tug-fill{height:100%;transition:width .25s ease;border-radius:999px}
 .ai-tug-fill.lead{background:#467d70}
 .ai-tug-fill.trail{background:#b8604d}
 .ai-tug-mid{position:absolute;top:0;bottom:0;left:50%;width:1px;background:rgba(35,51,42,.38);pointer-events:none}
 .ai-break-mini{width:54px;flex:none;height:5px;border-radius:999px;background:#e5decb;overflow:hidden;border:1px solid rgba(158,125,58,.24)}
 .ai-break-fill{height:100%;background:#c89535;transition:width .25s ease}
</style>
