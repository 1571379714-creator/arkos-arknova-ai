<script lang="ts">
 import { aiCoachState, setActiveReviewSeq } from './ai-coach-store.svelte';
 import { findReplayAnalysisEntry, getTurningPoints } from './ai-coach-utils';
 import type { TrainingAnalysis } from './types';
 import { locale, t, trServer } from './i18n';

 interface Props {
  analysis?: TrainingAnalysis | null;
  seq: number;
  busy?: boolean;
  onJump?: (targetReplayAtSeq: number) => void;
 }

 let {
  analysis = null,
  seq,
  busy = false,
  onJump = () => {},
 }: Props = $props();

 const effectiveAnalysis = $derived(analysis ?? aiCoachState.postGameAnalysis);
 const entry = $derived(findReplayAnalysisEntry(effectiveAnalysis, seq));
 const turningPoints = $derived(getTurningPoints(effectiveAnalysis));
 const isMultiPlayer = $derived((effectiveAnalysis?.overview?.totalPlayers || 2) >= 3);

 const activeTpIdx = $derived.by(() => {
  if (!turningPoints.length) return -1;
  const targetSeq = aiCoachState.activeReviewSeq ?? entry?.seq ?? seq;
  return turningPoints.findIndex((tp) => tp.seq === targetSeq);
 });

 function jumpTurning(delta: number) {
  if (!turningPoints.length) return;
  const base = activeTpIdx >= 0 ? activeTpIdx : delta > 0 ? -1 : 0;
  const nextIdx = (base + delta + turningPoints.length) % turningPoints.length;
  const tp = turningPoints[nextIdx];
  setActiveReviewSeq(tp.seq);
  onJump(Math.max(0, tp.seq - 1));
 }

 function signedPct(val: number): string {
  return `${val >= 0 ? '+' : ''}${val.toFixed(1)}%`;
 }

 function ratingTone(rating: string): string {
  if (/一选|best|高光|brilliant/i.test(rating)) return 'best';
  if (/好手|good/i.test(rating)) return 'good';
  if (/缓手|inacc/i.test(rating)) return 'inacc';
  if (/疑问|mistake/i.test(rating)) return 'mistake';
  if (/恶手|blunder/i.test(rating)) return 'blunder';
  return 'neutral';
 }
</script>

{#if effectiveAnalysis && (entry || turningPoints.length > 0)}
 <div class="replay-coach-strip" data-testid="replay-coach-strip" aria-label={t($locale, '回放 AI 教练条', 'Replay AI Coach Bar')}>
  {#if entry}
   <span class="rc-grade tone-{ratingTone(entry.rating)}">{trServer(entry.rating, $locale)}</span>
   {#if entry.winAfter !== undefined || entry.winDelta !== undefined}
    <span class="rc-win">
     {#if entry.winAfter !== undefined}{isMultiPlayer ? t($locale, '夺冠', '1st') : t($locale, '胜率', 'Win')} {entry.winAfter.toFixed(1)}%{/if}
     {#if entry.winDelta !== undefined}
      <em class:pos={entry.winDelta >= 0} class:neg={entry.winDelta < 0}>({signedPct(entry.winDelta)})</em>
     {/if}
    </span>
   {/if}
   <span class="rc-cmp" title={t($locale, `你的选择：${entry.chosen}\nArkos 推荐：${entry.suggested}`, `Your move: ${trServer(entry.chosen, 'en')}\nArkos pick: ${trServer(entry.suggested, 'en')}`)}>
    <b>{t($locale, '你', 'You')}</b> {trServer(entry.chosen, $locale)} · <b>AI</b> {trServer(entry.suggested, $locale)}
   </span>
  {:else}
   <span class="rc-idle">
    {t($locale, `回放教练已就绪 · 共 ${turningPoints.length} 处关键转折`, `Replay Coach ready · ${turningPoints.length} key turning point(s)`)}
   </span>
  {/if}

  {#if turningPoints.length > 0}
   <div class="rc-nav">
    <button type="button" disabled={busy} onclick={() => jumpTurning(-1)}>◀ {t($locale, '上一处转折', 'Prev Pivot')}</button>
    {#if activeTpIdx >= 0}
     <span class="rc-count">{activeTpIdx + 1}/{turningPoints.length}</span>
    {/if}
    <button type="button" disabled={busy} onclick={() => jumpTurning(1)}>{t($locale, '下一处转折', 'Next Pivot')} ▶</button>
   </div>
  {/if}
 </div>
{/if}

<style>
 .replay-coach-strip{display:flex;flex-wrap:wrap;align-items:center;gap:6px 10px;padding:5px 10px;background:#edf2e4;border:1px solid #c6d5be;border-radius:5px;font-size:11.5px;color:#2e483c;font-variant-numeric:tabular-nums;max-width:100%;box-sizing:border-box}
 .rc-grade{padding:1px 7px;border-radius:999px;font-weight:700;font-size:10.5px;white-space:nowrap}
 .rc-grade.tone-best{background:#daf0e2;color:#1a6741}
 .rc-grade.tone-good{background:#e2f0e8;color:#286846}
 .rc-grade.tone-inacc{background:#fbf0d9;color:#8c5d14}
 .rc-grade.tone-mistake{background:#f8e2d7;color:#9b451c}
 .rc-grade.tone-blunder{background:#fae5e1;color:#9e3123}
 .rc-grade.tone-neutral{background:#e3ebdc;color:#345449}
 .rc-win{white-space:nowrap;font-weight:600}
 .rc-win em{font-style:normal;margin-left:2px}
 .pos{color:#1c7b4d}.neg{color:#ba3c2d}
 .rc-cmp{min-width:0;flex:1 1 140px;white-space:normal;overflow-wrap:anywhere;color:#3a5044}
 .rc-idle{flex:1 1 auto;color:#526458}
 .rc-nav{display:inline-flex;flex-wrap:wrap;align-items:center;gap:4px;margin-left:auto;max-width:100%}
 .rc-nav button{min-height:24px;padding:2px 6px;border:1px solid #8aab9c;border-radius:4px;background:#fffdf2;color:#2b4a3d;font:inherit;font-size:10.5px;font-weight:600;cursor:pointer;white-space:nowrap}
 .rc-nav button:hover:not(:disabled){background:#e1ebd6}
 .rc-nav button:disabled{opacity:.5;cursor:default}
 .rc-count{font-size:10.5px;color:#5c6f60;font-weight:600}
</style>
