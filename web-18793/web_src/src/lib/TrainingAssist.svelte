<script lang="ts">
 import {onDestroy,onMount} from 'svelte';
 import {
  abortSharedCoachRequests,
  aiCoach,
  requestSharedAnalysis,
  requestSharedHint,
  setActiveReviewSeq,
 } from './ai-coach-store.svelte';
 import {buildHintUrl,extractRootWinrate,getTurningPoints,matchCandidateMeta} from './ai-coach-utils';
 import {cardHover} from './card-hover';
 import type {ReferenceCard} from './reference-types';
 import {
  COMPUTE_MODE_OPTIONS,
  budgetOptionsForMode,
  getActiveModelSummary,
  getCachedBackendMeta,
  isGen4TitanEligible,
  isGpuLocked,
  normalizeBudgetForMode,
  subscribeBackendMeta,
  type RuntimeHealthMetadata,
 } from './room-options';
 import type {Envelope,ExerciseState,TrainingHint,TrainingAnalysis,WinRateCandle} from './types';
 import {locale,t,cardNameL,trServer} from './i18n';
 type TrainingRoom=Envelope&{state?:ExerciseState};
 export let room:TrainingRoom;
 export let token='';
 export let busy=false;
 export let replaying=false;
 export let resolveCard:(id:string)=>ReferenceCard|undefined=()=>undefined;
 export let onhighlight:(target:{cardIds:string[];actions:string[]}|null)=>void=()=>{};
 export let onreplay:(seq:number)=>void=()=>{};
 export let onroom:(room:TrainingRoom)=>void=()=>{};
 let panel:'hint'|'analysis'|null=null;
 let retrying=false;
 let changingBudget=false;
 let error='';
 let hint:TrainingHint|null=null;
 let analysis:TrainingAnalysis|null=null;
 let backendMeta:RuntimeHealthMetadata|null=getCachedBackendMeta();
 let identity='';
 let nowMs=Date.now();
 let clockSkewMs=0;
 let lastServerStamp=0;
 let chartMode:'kline'|'line'='kline';
 let hoveredIdx:number|null=null;
 let activeTpIdx=0;

 $: state=room.state;
 $: currentIdentity=room.code+':'+room.you;
 $: if(identity!==currentIdentity){identity=currentIdentity;abortSharedCoachRequests();panel=null;hint=null;analysis=null;error='';hoveredIdx=null;activeTpIdx=0;onhighlight(null)}
 $: if(room.botStatus?.serverNow&&room.botStatus.serverNow!==lastServerStamp){lastServerStamp=room.botStatus.serverNow;clockSkewMs=room.botStatus.serverNow-Date.now()}
 $: botElapsed=room.botStatus?.running&&room.botStatus.startedAt?Math.max(0,(nowMs+clockSkewMs-room.botStatus.startedAt)/1000):0;
 $: gen4Eligible=isGen4TitanEligible(room.capacity,room.options,state,backendMeta);
 $: modelSummary=getActiveModelSummary(backendMeta,room.capacity,room.options,state);
 $: gpuLocked=isGpuLocked(backendMeta);
 $: effectiveCompute=gpuLocked||room.botCompute==='cpu'?'cpu':'gpu';
 $: budgetOptions=budgetOptionsForMode(effectiveCompute,gen4Eligible,backendMeta);
 $: effectiveBudget=normalizeBudgetForMode(room.botBudget,gen4Eligible);
 $: canChangeBudget=room.engine==='python'&&(room.botSeats?.length||0)>0&&room.you>=0&&!replaying&&!ended;
 let timer:ReturnType<typeof setInterval>|undefined;
 let unsubMeta:(()=>void)|undefined;
 onMount(()=>{
  unsubMeta=subscribeBackendMeta(meta=>{backendMeta=meta});
  timer=setInterval(()=>{if(room.botStatus?.running)nowMs=Date.now()},100);
 });
 onDestroy(()=>{if(unsubMeta)unsubMeta();if(timer)clearInterval(timer);onhighlight(null)});
 $: ended=state?.phase==='ended';
 $: isExamLocked=$aiCoach.coachMode==='exam'&&!ended;
 $: isWinrateLocked=$aiCoach.coachMode==='winrate'&&!ended;
 $: isHintLocked=isExamLocked||isWinrateLocked;
 $: if(isHintLocked&&panel==='hint'){panel=null;hint=null;onhighlight(null)}
 $: loading=(panel==='hint'&&$aiCoach.hintLoading)||(panel==='analysis'&&$aiCoach.analysisLoading);
 $: if(panel==='hint'&&!isHintLocked&&$aiCoach.liveHint&&$aiCoach.liveHint.seq===room.seq&&$aiCoach.liveHint.player===room.you){hint=$aiCoach.liveHint}
 $: if(panel==='analysis'&&$aiCoach.postGameAnalysis){analysis=$aiCoach.postGameAnalysis}
 $: ownDecision=room.you>=0&&!!state&&state.phase!=='ended'&&!room.botSeats?.includes(room.you)&&(state.pending.length>0?state.pending.some(q=>q.player===room.you):state.phase==='playing'&&state.active===room.you);
 $: canHint=ownDecision&&!busy&&!replaying&&!isHintLocked;
 $: stale=!!hint&&(hint.seq!==room.seq||hint.player!==room.you);
 $: hintMeta=hint?.hintMeta||null;
 $: hintRoot=extractRootWinrate(hint);
 $: hintSearchStats=hintMeta?.searchStats||null;
 $: hintPlayers=hintRoot.nPlayers||state?.players?.length||room.capacity||2;
 $: beliefShown=!!hintMeta&&(hintMeta.beliefApplied===true||(hintMeta.beliefApplied===undefined&&!!hintMeta.beliefQueried&&!!hintMeta.searched));
 $: analysisMultiPlayer=(overview?.totalPlayers||state?.players?.length||room.capacity||2)>=3;
 $: winMetricNoun=analysisMultiPlayer?'夺冠率':'胜率';

 async function request(path:string,body?:unknown){const response=await fetch(`/api/rooms/${room.code}/${path}`,{method:body===undefined?'GET':'POST',headers:{Authorization:`Bearer ${token}`,'Content-Type':'application/json'},...(body===undefined?{}:{body:JSON.stringify(body)})});const data=await response.json();if(!response.ok)throw Error(data.error||'请求失败');return data}
 async function load(kind:'hint'|'analysis'){
  if(room.you<0||(kind==='hint'&&(!canHint||isHintLocked||$aiCoach.hintLoading))||(kind==='analysis'&&(!ended||$aiCoach.analysisLoading)))return;
  panel=kind;error='';hoveredIdx=null;activeTpIdx=0;onhighlight(null);
  const requestedIdentity=currentIdentity;
  try{
   if(kind==='hint'){
    hint=null;
    const url=buildHintUrl(room.code,room,'ondemand',$aiCoach.coachBudgetMode,undefined,backendMeta);
    const result=await requestSharedHint({
     roomCode:room.code,
     seat:room.you,
     token,
     url,
     silent:false,
     isStillCurrent:()=>requestedIdentity===currentIdentity&&!isHintLocked,
    });
    if(requestedIdentity!==currentIdentity||isHintLocked)return;
    if(result)hint=result;
   }else{
    analysis=$aiCoach.postGameAnalysis;
    const result=await requestSharedAnalysis({
     roomCode:room.code,
     seat:room.you,
     token,
     force:!$aiCoach.postGameAnalysis,
    });
    if(requestedIdentity!==currentIdentity)return;
    if(result)analysis=result;
   }
  }catch(e){
   if(requestedIdentity!==currentIdentity)return;
   error=e instanceof Error?e.message:String(e);
  }
 }
 async function setBotSetting(payload:{budget?:string;compute?:string}){
  if(!canChangeBudget||changingBudget)return;
  const safePayload=gpuLocked&&payload.compute==='gpu'?{...payload,compute:'cpu'}:payload;
  changingBudget=true;error='';
  const requestedIdentity=currentIdentity;
  try{const next=await request('bot-budget',safePayload);if(requestedIdentity===currentIdentity)onroom(next)}catch(e){if(requestedIdentity===currentIdentity)error=String(e)}finally{changingBudget=false}
 }
 async function retry(){if(!(room.isHost??room.you===0)||retrying||busy)return;retrying=true;error='';const requestedIdentity=currentIdentity;try{const next=await request('bots/retry',{});if(requestedIdentity===currentIdentity)onroom(next)}catch(e){if(requestedIdentity===currentIdentity)error=String(e)}finally{retrying=false}}
 function inspect(seq:number){panel=null;setActiveReviewSeq(seq);onhighlight(null);onreplay(Math.max(0,seq-1))}
 $: turningPoints=getTurningPoints(analysis);
 $: activeTp=turningPoints[Math.min(activeTpIdx,Math.max(0,turningPoints.length-1))]||null;
 function jumpTp(delta:number){if(!turningPoints.length)return;activeTpIdx=(activeTpIdx+delta+turningPoints.length)%turningPoints.length;inspect(turningPoints[activeTpIdx].seq)}
 function extractCardIds(text:string){return [...new Set([...text.matchAll(/\b(\d{3})\b/g)].map(m=>m[1]))].filter(id=>!!resolveCard(id))}
 function recHighlight(rec:TrainingHint['recommendations'][number]){
  const ids=new Set<string>(extractCardIds(rec.label+' '+(rec.reasons||[]).join(' ')));
  const actions=new Set<string>();
  const cmd=(rec.command||{}) as Record<string,unknown>;
  if(typeof cmd.action==='string')actions.add(cmd.action);
  if(Array.isArray(cmd.cards))cmd.cards.forEach(c=>{if(typeof c==='string'&&resolveCard(c))ids.add(c)});
  if(Array.isArray(cmd.slots))cmd.slots.forEach(idx=>{const cid=state?.display?.[Number(idx)];if(cid)ids.add(cid)});
  if(typeof cmd.target==='string'){
   const parsedCardIds=extractCardIds(cmd.target);parsedCardIds.forEach(id=>ids.add(id));
   if(/["']?animals["']?/.test(cmd.target))actions.add('animals');
   if(/["']?build["']?/.test(cmd.target))actions.add('build');
   if(/["']?cards["']?/.test(cmd.target))actions.add('cards');
   if(/["']?association["']?/.test(cmd.target))actions.add('association');
   if(/["']?sponsors["']?/.test(cmd.target))actions.add('sponsors');
  }
  const lbl=rec.label||'';
  if(lbl.includes('动物')&&!actions.size&&/执行动物|动物卡/.test(lbl))actions.add('animals');
  if(/执行建造|建造行动|建造卡/.test(lbl))actions.add('build');
  if(/执行卡牌|卡牌行动|卡牌卡/.test(lbl))actions.add('cards');
  if(/执行协会|协会行动|协会卡/.test(lbl))actions.add('association');
  if(/执行赞助商|赞助商行动|赞助商卡/.test(lbl))actions.add('sponsors');
  return ids.size||actions.size?{cardIds:[...ids],actions:[...actions]}:null;
 }
 function closePanel(){panel=null;hoveredIdx=null;onhighlight(null)}
 const number=(value:number)=>Number.isFinite(value)?value.toFixed(2):'—';
 const signedPct=(value:number)=>`${value>=0?'+':''}${value.toFixed(1)}%`;
 const gradeClass=(g:string)=>String(g||'b').toLowerCase().replace(/\+$/,'-plus').replace(/-$/,'-minus');

 // SVG K-Line geometry constants
 const SVG_W=760,SVG_H=248,PAD_L=42,PAD_R=16,PAD_T=20,PAD_B=30;
 const PLOT_W=SVG_W-PAD_L-PAD_R;
 const PLOT_H=SVG_H-PAD_T-PAD_B;
 const yOf=(pct:number)=>PAD_T+((100-Math.max(0,Math.min(100,pct)))/100)*PLOT_H;
 $: kline=analysis?.kline||[];
 $: slotW=PLOT_W/Math.max(1,kline.length);
 $: candleW=Math.max(3.5,Math.min(16,slotW*0.62));
 const xOf=(i:number,len:number)=>PAD_L+(i+0.5)*(PLOT_W/Math.max(1,len));
 $: xLabelStep=Math.max(1,Math.ceil(kline.length/10));
 $: closeLinePoints=kline.map((c,i)=>`${xOf(i,kline.length).toFixed(1)},${yOf(c.close).toFixed(1)}`).join(' ');
 $: areaPolygon=kline.length
  ?`${xOf(0,kline.length).toFixed(1)},${yOf(0).toFixed(1)} ${closeLinePoints} ${xOf(kline.length-1,kline.length).toFixed(1)},${yOf(0).toFixed(1)}`
  :'';
 $: activeCandle=(hoveredIdx!==null&&kline[hoveredIdx])?kline[hoveredIdx]:null;
 $: overview=analysis?.overview||null;
 $: baseWin=overview?.baseWinPct??50;
</script>

<svelte:window on:keydown={e=>{if(e.key==='Escape')closePanel()}}/>
<div class="training-tools" aria-label={t($locale,'训练助手','AI Training Tools')}>
 {#if room.you>=0}<button data-testid="training-live-hint-btn" disabled={$aiCoach.hintLoading||!canHint||isHintLocked} title={isExamLocked?t($locale,'实战考核模式已锁定实时提示，终局后解锁','Live hints locked in Exam mode until game end'):isWinrateLocked?t($locale,'无剧透胜率模式已锁定实时提示以防剧透；如需看建议请切至随行教练或按需点拨','Hints locked in spoiler-free Winrate mode'):replaying?t($locale,'回到最新局面后查看提示','Exit replay to view hints'):ownDecision?t($locale,'查看当前决策的建议与原因','Inspect AI recommendations for this decision'):t($locale,'轮到你作决策时可查看提示','Available on your decision')} on:click={()=>load('hint')}>{isExamLocked?t($locale,'考核中已锁提示','Exam Locked'):isWinrateLocked?t($locale,'无剧透已锁提示','Spoiler-Free'):$aiCoach.hintLoading&&panel==='hint'?t($locale,'获取提示中…','Loading…'):t($locale,'实时提示','Live Hint')}</button>{/if}
 {#if ended&&room.you>=0}<button data-testid="training-analysis-btn" disabled={$aiCoach.analysisLoading||busy} on:click={()=>load('analysis')}>{$aiCoach.analysisLoading&&panel==='analysis'?t($locale,'评价中…','Analyzing…'):t($locale,'赛后评价','Post-Game Review')}</button>{/if}
 {#if canChangeBudget}<select class="bot-budget-select" aria-label={t($locale,'AI思考深度','AI Depth')} title={`${modelSummary.badgeText} · ${effectiveCompute==='cpu'?t($locale,'纯 CPU','CPU'):'GPU boost'}`} value={effectiveBudget} disabled={busy||changingBudget} on:change={e=>setBotSetting({budget:e.currentTarget.value})}>{#each budgetOptions as opt (opt.value)}<option value={opt.value}>{trServer(opt.label,$locale)}</option>{/each}</select><select class="bot-compute-select" aria-label={t($locale,'AI算力模式','AI Compute')} title={gpuLocked?t($locale,'宿主机 GPU 训练占卡中，已锁定纯 CPU 推理','Host GPU locked by training; using CPU'):t($locale,'切换 GPU boost 或 纯 CPU 推理','Switch GPU boost or CPU')} value={effectiveCompute} disabled={busy||changingBudget} on:change={e=>setBotSetting({compute:e.currentTarget.value})}>{#each COMPUTE_MODE_OPTIONS as opt (opt.value)}<option value={opt.value} disabled={opt.value==='gpu'&&gpuLocked}>{opt.value==='gpu'?(gpuLocked?t($locale,'GPU（训练占卡）','GPU (Busy)'):'GPU boost'):t($locale,'纯 CPU','CPU')}</option>{/each}</select>{/if}
 {#if room.botStatus?.running}<span class="bot-status" role="status" title={(room.names[room.botStatus.player]||t($locale,`第${room.botStatus.player+1}席机器人`,`Bot P${room.botStatus.player+1}`))+t($locale,' · 正在思考',' · Thinking')}>{room.names[room.botStatus.player]||t($locale,`第${room.botStatus.player+1}席机器人`,`Bot P${room.botStatus.player+1}`)} · {t($locale,'正在思考','Thinking')}{botElapsed>0?` ${botElapsed.toFixed(1)}s`:''}</span>{/if}
 {#if room.botStatus?.error}<span class="bot-problem" role="alert" title={room.botStatus.error}>{t($locale,'机器人遇到问题：','Bot error: ')}{trServer(room.botStatus.error,$locale)}</span>{#if room.isHost??room.you===0}<button disabled={retrying||busy} on:click={retry}>{retrying?t($locale,'重试中…','Retrying…'):t($locale,'重试机器人','Retry Bot')}</button>{/if}{/if}
 {#if error&&!panel}<span class="bot-problem" role="alert" title={error}>{trServer(error,$locale)}</span>{/if}
</div>

{#if panel}
 <div class="training-panel" class:analysis-wide={panel==='analysis'} role="dialog" aria-modal="false" aria-labelledby="training-title" tabindex="-1">
  <header><h2 id="training-title">{panel==='hint'?t($locale,'实时提示','Live AI Hint'):t($locale,'赛后战略复盘','Post-Game AI Review')}</h2><button aria-label={t($locale,'关闭训练面板','Close panel')} on:click={closePanel}>{t($locale,'关闭 ×','Close ×')}</button></header>
  <div class="panel-content">
   {#if loading}<p role="status">{t($locale,'正在评估整局决策并生成胜率 K 线，请稍候…','Evaluating match decisions and winrate chart, please wait…')}</p>{/if}
   {#if error}<p class="bot-problem" role="alert">{trServer(error,$locale)}</p>{/if}
   {#if panel==='hint'&&hint}
    <p class="metadata">{t($locale,`回合 ${hint.turn} · 事件 ${hint.seq} · ${hint.method}`,`Turn ${hint.turn} · Event ${hint.seq} · ${hint.method}`)}</p>
    {#if hintMeta}
     <div class="hint-meta-bar" data-testid="training-hint-meta">
      <span class="hm-pill hm-model" title={`${hintMeta.modelLabel||hintMeta.model||''} ${hintMeta.budgetLabel||hintMeta.budget||''}`}>
       {hintMeta.modelLabel||hintMeta.model||'Arkos AI'}{#if hintMeta.budgetLabel||hintMeta.budget} · {hintMeta.budgetLabel||hintMeta.budget}{/if}
      </span>
      <span class="hm-pill" class:hm-searched={hintMeta.searched} class:hm-fast={!hintMeta.searched}>
       {#if hintMeta.searched}
        🔍 搜索{#if hintSearchStats?.wall_ms!==undefined} {Math.round(hintSearchStats.wall_ms)}ms{/if}{#if hintSearchStats?.pol_states!==undefined||hintSearchStats?.val_states!==undefined} · {hintSearchStats?.pol_states??0}p/{hintSearchStats?.val_states??0}v{/if}
       {:else if hintMeta.smartSkipped}
        ⚡ 高置信快跳
       {:else}
        ⚡ 0-sim V_obs
       {/if}
      </span>
      {#if beliefShown}
       <span class="hm-pill hm-belief" title={hintMeta.beliefFinalWeightedWorlds!==undefined?`终局卡信念加权采样 ${hintMeta.beliefFinalWeightedWorlds} 世界`:hintSearchStats?.bel_states!==undefined?`终局卡信念采样 ${hintSearchStats.bel_states} 态`:'终局卡信念已参与搜索采样'}>🧠 BeliefFinal{#if hintSearchStats?.bel_states!==undefined} · {hintSearchStats.bel_states}b{/if}</span>
      {/if}
      {#if hintMeta.degradedReason==='gpu_locked_by_training'||hintMeta.gpuLocked}
       <span class="hm-pill hm-fast" title="当前宿主机 GPU 被训练占用，后端已安全降级为纯 CPU 推理">🖥️ 训练占卡 · 纯 CPU</span>
      {/if}
      {#if hintRoot.rootSearchWinPct!==null||hintRoot.winrate!==null||hintRoot.expectedRank!==null||hintRoot.vMgnMean!==null||hintRoot.remTurnsHat!==null||hintRoot.remBreaksHat!==null}
       <span class="hm-pill hm-vobs">
        {#if hintRoot.searched&&hintRoot.rootSearchWinPct!==null}搜索{hintPlayers>=3?'夺冠':'胜率'} {hintRoot.rootSearchWinPct.toFixed(1)}%{#if hintRoot.winrate!==null} · 0-sim {hintRoot.winrate.toFixed(1)}%{/if}{:else if hintRoot.winrate!==null}{hintPlayers>=3?'夺冠':'胜率'} {hintRoot.winrate.toFixed(1)}%{/if}
        {#if hintPlayers>=3&&hintRoot.expectedRank!==null}{#if hintRoot.winrate!==null||hintRoot.rootSearchWinPct!==null} · {/if}预计第 {hintRoot.expectedRank.toFixed(2)} 名{/if}
        {#if hintRoot.vMgnMean!==null}{#if hintRoot.winrate!==null||hintRoot.rootSearchWinPct!==null||(hintPlayers>=3&&hintRoot.expectedRank!==null)} · {/if}预计 {hintRoot.vMgnMean>=0?'+':''}{hintRoot.vMgnMean.toFixed(1)} 分{/if}
        {#if hintRoot.remTurnsHat!==null||hintRoot.remBreaksHat!==null}{#if hintRoot.winrate!==null||hintRoot.rootSearchWinPct!==null||(hintPlayers>=3&&hintRoot.expectedRank!==null)||hintRoot.vMgnMean!==null} · {/if}~{hintRoot.remTurnsHat!==null?`${Math.round(hintRoot.remTurnsHat)} 回合`:''}{hintRoot.remTurnsHat!==null&&hintRoot.remBreaksHat!==null?' / ':''}{hintRoot.remBreaksHat!==null?`${hintRoot.remBreaksHat.toFixed(1)} 休`:''}{/if}
       </span>
      {/if}
     </div>
    {/if}
    {#if hintMeta?.fallback}<p class="warning hint-fallback" data-testid="training-hint-fallback" role="status">⚠️ 推理已回退：{hintMeta.fallbackModel||'备选模型'}{hintMeta.fallbackReason?`（${hintMeta.fallbackReason}）`:''}</p>{/if}
    {#if stale}<p class="outdated" role="status">局面已更新，这份提示已过期。</p><button disabled={!canHint||loading} on:click={()=>load('hint')}>获取当前局面提示</button>
    {:else}
     <p class="explanation">建议供你比较和判断，请按原有操作自行选择。悬停建议条可高亮对应桌面目标或卡牌。</p>
     {#each hint.warnings||[] as warning}<p class="warning">{warning}</p>{/each}
     {#each hint.recommendations||[] as recommendation,i}
      {@const ids=extractCardIds(recommendation.label)}
      {@const cm=matchCandidateMeta(hint,recommendation,i)}
      <article class="hint-entry" on:mouseenter={()=>onhighlight(recHighlight(recommendation))} on:mouseleave={()=>onhighlight(null)}>
       <div class="entry-title">
        <strong>{i+1}. {trServer(recommendation.label,$locale)}</strong>
        <span class="entry-badges">
         {#if cm?.searched && (cm.searchWinPct!==null||cm.searchQ!==null)}
          <em class="hm-search-stat">{hintPlayers>=3?t($locale,'搜索夺冠率','Search 1st'):t($locale,'搜索胜率','Search Win')} {cm.searchWinPct!==null?`${cm.searchWinPct.toFixed(1)}%`:'—'}{#if cm.searchQ!==null} (Q {cm.searchQ>=0?'+':''}{cm.searchQ.toFixed(2)}){/if}</em>
         {/if}
         {#if cm?.priorProbPct!==null&&cm?.priorProbPct!==undefined}
          <em class="hm-prior-stat">{t($locale,'先验策略','Prior')} {cm.priorProbPct.toFixed(1)}%</em>
         {/if}
         <span>{t($locale,'估值','Score')} {number(recommendation.score)}</span>
        </span>
       </div>
       {#if ids.length}<div class="hint-cards">{#each ids as cid}{@const card=resolveCard(cid)}{#if card}<span class="hint-card-chip" use:cardHover={card}>#{card.id} {cardNameL(card,$locale)}</span>{/if}{/each}</div>{/if}
       <ul>{#each recommendation.reasons||[] as reason}<li>{trServer(reason,$locale)}</li>{/each}</ul>
      </article>
     {:else}<p>{hint.needsUndo?'当前无法支付毒费。请使用回合修订入口，重新选择带毒行动卡以清除毒液，或保留足够钱币支付毒费。':'当前局面没有可展示的建议。'}</p>{/each}
    {/if}
   {/if}

   {#if panel==='analysis'&&analysis}
    <p class="metadata">{analysis.name} · {t($locale,`已评估 ${analysis.decisions} 次有效决策`,`${analysis.decisions} decisions analyzed`)} · {analysis.method}</p>

    {#if overview}
     <section class="review-overview">
      <div class="verdict-row">
       <div class="grade-badge grade-{gradeClass(overview.grade)}" title={t($locale,'十二档四维综合评级（S+/S/S-/A+/A/A-/B+/B/B-/C/D/F）：实战成果 40% + 战略决策 28% + 失误控制 17% + 局势掌控 15%','12-tier 4-pillar rating (S+ to F): Result 40% + Strategy 28% + Discipline 17% + Control 15%')}>{overview.grade}</div>
       <div class="verdict-copy">
        <div class="verdict-headline">
         <strong>{t($locale,`第 ${overview.rank} / ${overview.totalPlayers} 名 · ${overview.score} 分`,`Rank #${overview.rank} / ${overview.totalPlayers} · ${overview.score} pts`)}</strong>
         {#if overview.ratingScore!==undefined}<span class="rating-score-pill" data-testid="review-rating-score">{t($locale,'综合评分 ','Rating ')}{overview.ratingScore.toFixed(1)}{overview.gradeLabel?` · ${trServer(overview.gradeLabel,$locale)}`:''}</span>{/if}
         {#if overview.rank>1}<span class="score-gap">{t($locale,`落后第一名 ${Math.abs(overview.scoreDiffToWinner)} 分`,`-${Math.abs(overview.scoreDiffToWinner)} vs 1st`)}</span>{:else}<span class="score-win">{t($locale,'本局夺冠','Winner')}</span>{/if}
        </div>
        <p>{trServer(overview.verdict,$locale)}</p>
        {#if overview.ratingBreakdown}
         {@const rb=overview.ratingBreakdown}
         <div class="rating-pillars" data-testid="review-rating-pillars" aria-label={t($locale,'四维评分拆解','4-pillar rating breakdown')}>
          <span>{t($locale,'实战成果','Result')} <b>{rb.result.toFixed(0)}</b></span>
          <span>{t($locale,'战略决策','Strategy')} <b>{rb.strategy.toFixed(0)}</b></span>
          <span>{t($locale,'失误控制','Discipline')} <b>{rb.discipline.toFixed(0)}</b></span>
          <span>{t($locale,'局势掌控','Control')} <b>{rb.trajectory.toFixed(0)}</b></span>
          {#if overview.gradeCapNote}<em class="rating-cap-note">({trServer(overview.gradeCapNote,$locale)})</em>{/if}
         </div>
        {/if}
       </div>
      </div>
      <div class="kpi-grid kpi-go">
       <div class="kpi-card kpi-accent">
        <small>{t($locale,'AI 综合吻合度','AI Match Score')}</small>
        <b>{(overview.aiMatchScore??overview.agreementRate).toFixed(1)}<span class="kpi-unit"> / 100</span></b>
        <span>{t($locale,'类围棋复盘吻合度评分','Go-style move agreement')}</span>
       </div>
       <div class="kpi-card">
        <small>{t($locale,'一选率（Top-1）','Top-1 Match Rate')}</small>
        <b>{(overview.top1Rate??overview.agreementRate).toFixed(1)}%</b>
        <span>{t($locale,`主行动一选 ${(overview.mainTop1Rate??overview.agreementRate).toFixed(1)}%（${overview.mainDecisions??0}步）`,`Main actions ${(overview.mainTop1Rate??overview.agreementRate).toFixed(1)}% (${overview.mainDecisions??0})`)}</span>
       </div>
       <div class="kpi-card">
        <small>{t($locale,'前二 / 前三选率','Top-2 / Top-3 Rate')}</small>
        <b>{(overview.top2Rate??overview.agreementRate).toFixed(1)}% / {(overview.top3Rate??overview.agreementRate).toFixed(1)}%</b>
        <span>{t($locale,`平均概率差 ${overview.avgProbGap.toFixed(1)}%`,`Avg prob gap ${overview.avgProbGap.toFixed(1)}%`)}</span>
       </div>
       <div class="kpi-card">
        <small>{t($locale,'单步均损 / 最大回撤','Avg Loss / Drawdown')}</small>
        <b>-{(overview.avgWinLoss??0).toFixed(2)}%</b>
        <span>{t($locale,`最大回撤 -${overview.maxDrawdown.toFixed(1)}% · 峰 ${overview.peakWinPct.toFixed(0)}%`,`Max DD -${overview.maxDrawdown.toFixed(1)}% · Peak ${overview.peakWinPct.toFixed(0)}%`)}</span>
       </div>
      </div>

      {#if overview.moveQuality && analysis.decisions>0}
       {@const mq=overview.moveQuality}
       {@const tot=Math.max(1,mq.best+mq.good+mq.inaccuracy+mq.mistake+mq.blunder)}
       <div class="go-quality-box">
        <div class="go-quality-head">
         <strong>{t($locale,`招法质量分布（共 ${tot} 步）`,`Move Quality (${tot} moves)`)}</strong>
         <small>{t($locale,`一选 ${mq.best} · 好手 ${mq.good} · 缓手 ${mq.inaccuracy} · 疑问手 ${mq.mistake} · 恶手 ${mq.blunder}`,`Best ${mq.best} · Good ${mq.good} · Inacc ${mq.inaccuracy} · Mistake ${mq.mistake} · Blunder ${mq.blunder}`)}</small>
        </div>
        <div class="go-quality-bar" aria-label={t($locale,'招法质量五级分布','Move quality distribution')}>
         {#if mq.best>0}<div class="q-seg q-best" style={`width:${(100*mq.best/tot).toFixed(2)}%`} title={`Best ${mq.best} (${(100*mq.best/tot).toFixed(1)}%)`}></div>{/if}
         {#if mq.good>0}<div class="q-seg q-good" style={`width:${(100*mq.good/tot).toFixed(2)}%`} title={`Good ${mq.good} (${(100*mq.good/tot).toFixed(1)}%)`}></div>{/if}
         {#if mq.inaccuracy>0}<div class="q-seg q-inacc" style={`width:${(100*mq.inaccuracy/tot).toFixed(2)}%`} title={`Inaccuracy ${mq.inaccuracy} (${(100*mq.inaccuracy/tot).toFixed(1)}%)`}></div>{/if}
         {#if mq.mistake>0}<div class="q-seg q-mistake" style={`width:${(100*mq.mistake/tot).toFixed(2)}%`} title={`Mistake ${mq.mistake} (${(100*mq.mistake/tot).toFixed(1)}%)`}></div>{/if}
         {#if mq.blunder>0}<div class="q-seg q-blunder" style={`width:${(100*mq.blunder/tot).toFixed(2)}%`} title={`Blunder ${mq.blunder} (${(100*mq.blunder/tot).toFixed(1)}%)`}></div>{/if}
        </div>
        <div class="go-quality-legend">
         <span><i class="q-dot q-best"></i>{t($locale,'一选','Best')} {(100*mq.best/tot).toFixed(1)}%</span>
         <span><i class="q-dot q-good"></i>{t($locale,'好手','Good')} {(100*mq.good/tot).toFixed(1)}%</span>
         <span><i class="q-dot q-inacc"></i>{t($locale,'缓手','Inacc')} {(100*mq.inaccuracy/tot).toFixed(1)}%</span>
         <span><i class="q-dot q-mistake"></i>{t($locale,'疑问手','Mistake')} {(100*mq.mistake/tot).toFixed(1)}%</span>
         <span><i class="q-dot q-blunder"></i>{t($locale,'恶手','Blunder')} {(100*mq.blunder/tot).toFixed(1)}%</span>
        </div>
       </div>
      {/if}
     </section>
    {:else}
     <p>{trServer(analysis.summary,$locale)}</p>
    {/if}

    {#if kline.length>0}
     <section class="kline-section">
      <div class="section-bar">
       <div>
        <h3>随回合实时{winMetricNoun} K 线</h3>
        <small>点击任意回合柱可直接跳转回放；虚线为休息节点与 {overview?.totalPlayers||2} 人局均势基线（{baseWin.toFixed(1)}%）</small>
       </div>
       <div class="chart-toggle" role="group" aria-label="图表样式切换">
        <button type="button" class:active={chartMode==='kline'} on:click={()=>chartMode='kline'}>K 线（OHLC）</button>
        <button type="button" class:active={chartMode==='line'} on:click={()=>chartMode='line'}>走势折线</button>
       </div>
      </div>
      <div class="kline-legend">
       <span><i class="swatch up"></i>{winMetricNoun}上升（收盘≥开盘）</span>
       <span><i class="swatch down"></i>{winMetricNoun}回落（收盘&lt;开盘）</span>
       <span><i class="swatch brk"></i>休息节点</span>
       <span><i class="swatch base"></i>均势基线 {baseWin.toFixed(1)}%</span>
      </div>
      <div class="kline-wrap">
       <svg viewBox={`0 0 ${SVG_W} ${SVG_H}`} class="kline-svg" role="img" aria-label="随回合实时胜率K线图" on:mouseleave={()=>hoveredIdx=null}>
        {#each [0,25,50,75,100] as tick}
         {@const ty=yOf(tick)}
         <line x1={PAD_L} x2={SVG_W-PAD_R} y1={ty} y2={ty} class="grid-line"/>
         <text x={PAD_L-6} y={ty+3.5} class="axis-y">{tick}%</text>
        {/each}
        <line x1={PAD_L} x2={SVG_W-PAD_R} y1={yOf(baseWin)} y2={yOf(baseWin)} class="base-line"/>

        {#each analysis.breaks||[] as brk}
         {@const bx=PAD_L+brk.candleIndex*slotW}
         <line x1={bx} x2={bx} y1={PAD_T} y2={PAD_T+PLOT_H} class="break-line"/>
         <text x={bx+3} y={PAD_T+10} class="break-label">休{brk.round-1}</text>
        {/each}

        {#if chartMode==='line'}
         <polygon points={areaPolygon} class="line-area"/>
         <polyline points={closeLinePoints} class="line-stroke"/>
        {:else}
         <polyline points={closeLinePoints} class="kline-trend-ghost"/>
        {/if}

        {#each kline as c,i (c.index)}
         {@const cx=xOf(i,kline.length)}
         {@const up=c.close>=c.open}
         {@const bodyTop=yOf(Math.max(c.open,c.close))}
         {@const bodyBot=yOf(Math.min(c.open,c.close))}
         {@const bodyH=Math.max(2.5,bodyBot-bodyTop)}
         {@const isHov=hoveredIdx===i}
         <g class="candle-col" class:hovered={isHov} on:mouseenter={()=>hoveredIdx=i} on:focus={()=>hoveredIdx=i} on:click={()=>inspect(c.seq)} role="button" tabindex="0" aria-label={`${c.label} 开盘 ${c.open}% 收盘 ${c.close}% 点击回放`} on:keydown={e=>{if(e.key==='Enter'||e.key===' ')inspect(c.seq)}}>
          <rect x={PAD_L+i*slotW} y={PAD_T} width={slotW} height={PLOT_H} class="hit-band"/>
          {#if chartMode==='kline'}
           <line x1={cx} x2={cx} y1={yOf(c.high)} y2={yOf(c.low)} class={up?'wick up':'wick down'}/>
           <rect x={cx-candleW/2} y={bodyTop} width={candleW} height={bodyH} rx="1.2" class={up?'body up':'body down'}/>
          {:else}
           <circle cx={cx} cy={yOf(c.close)} r={isHov?5:3.2} class={up?'dot-pt up':'dot-pt down'}/>
          {/if}
          {#if c.tag==='turning_down'}
           <text x={cx} y={Math.max(PAD_T+10,yOf(c.high)-5)} class="tag-marker down">▼</text>
          {:else if c.tag==='turning_up'||c.tag==='peak'}
           <text x={cx} y={Math.max(PAD_T+10,yOf(c.high)-5)} class="tag-marker up">▲</text>
          {/if}
          {#if i===0||i===kline.length-1||i%xLabelStep===0}
           <text x={cx} y={SVG_H-9} class="axis-x">{c.label}</text>
          {/if}
         </g>
        {/each}
       </svg>
      </div>
      <div class="kline-hud" role="status">
       {#if activeCandle}
        <strong>{activeCandle.label}</strong>
        <span>开 <b>{activeCandle.open.toFixed(1)}%</b> → 收 <b>{activeCandle.close.toFixed(1)}%</b> (<em class:pos={activeCandle.delta>=0} class:neg={activeCandle.delta<0}>{signedPct(activeCandle.delta)}</em>)</span>
        <span>高 {activeCandle.high.toFixed(1)}% / 低 {activeCandle.low.toFixed(1)}%</span>
        {#if (overview?.totalPlayers||2)>2}<span>预计名次 {activeCandle.expRankOpen.toFixed(1)} → {activeCandle.expRankClose.toFixed(1)}</span>{/if}
        <span class="hud-act">主行动：{activeCandle.actionLabel}</span>
        <span class="hud-tip">点击直达回放</span>
       {:else}
        <span>将鼠标悬停（或点击）任意回合 K 线柱，可查看该回合开/高/低/收{winMetricNoun}并一键跳回该局面。</span>
       {/if}
      </div>
     </section>
    {/if}

    {#if analysis.phases?.length}
     <section class="review-block">
      <h3>分阶段走势复盘</h3>
      <div class="phase-grid">
       {#each analysis.phases as ph}
        <div class="phase-card">
         <div class="phase-top">
          <strong>{ph.name}</strong>
          <small>{ph.turnRange}</small>
         </div>
         <div class="phase-nums">
          <span>{ph.startWinPct.toFixed(1)}% → {ph.endWinPct.toFixed(1)}%</span>
          <b class:pos={ph.deltaPct>=0} class:neg={ph.deltaPct<0}>{signedPct(ph.deltaPct)}</b>
         </div>
         {#if ph.top1Rate!==undefined}
          <div class="phase-go-meta">一选率 <b>{ph.top1Rate.toFixed(1)}%</b>{#if ph.blunderCount} · <em class="neg">恶手 {ph.blunderCount}</em>{/if}</div>
         {/if}
         <p>{ph.commentary}</p>
         {#if ph.dominantActions?.length}<div class="phase-tags">{#each ph.dominantActions as tag}<span>{tag}</span>{/each}</div>{/if}
        </div>
       {/each}
      </div>
     </section>
    {/if}

    {#if analysis.insights}
     <section class="review-block">
      <h3>核心诊断与启发性建议</h3>
      <div class="insights-cols">
       <div class="insight-col good">
        <h4>本局亮点</h4>
        {#each analysis.insights.strengths||[] as item}
         <div class="insight-card">
          <div class="insight-head"><strong>{item.title}</strong><span>{item.metric}</span></div>
          <p>{item.detail}</p>
         </div>
        {/each}
       </div>
       <div class="insight-col improve">
        <h4>最有价值的改进方向</h4>
        {#each analysis.insights.improvements||[] as item}
         <div class="insight-card">
          <div class="insight-head"><strong>{item.title}</strong><span>{item.metric}</span></div>
          <p>{item.detail}</p>
         </div>
        {/each}
       </div>
      </div>

      {#if analysis.insights.categoryBreakdown?.length}
       <div class="cat-breakdown">
        <h4>按决策类型分歧分布</h4>
        <div class="cat-rows">
         {#each analysis.insights.categoryBreakdown as cat}
          <div class="cat-row">
           <span class="cat-name">{cat.category}</span>
           <div class="cat-bar-bg"><div class="cat-bar-fill" style={`width:${Math.min(100,Math.max(4,cat.avgProbGap))}%`}></div></div>
           <span class="cat-stat">{cat.count}步 · 大分歧 {cat.mismatchCount} · 均差 {cat.avgProbGap.toFixed(0)}%</span>
          </div>
         {/each}
        </div>
       </div>
      {/if}
     </section>
    {/if}

    {#if turningPoints.length && activeTp}
     <section class="review-block tp-navigator" aria-label="关键转折逐题复盘">
      <div class="tp-nav-head">
       <h3>关键转折逐题复盘（第 {Math.min(activeTpIdx,turningPoints.length-1)+1} / {turningPoints.length} 处）</h3>
       <div class="tp-nav-btns">
        <button type="button" disabled={busy||turningPoints.length<=1} on:click={()=>jumpTp(-1)}>◀ 上一处转折</button>
        <button type="button" disabled={busy} on:click={()=>inspect(activeTp.seq)}>跳至回合 {activeTp.turn} · 事件 {activeTp.seq}</button>
        <button type="button" disabled={busy||turningPoints.length<=1} on:click={()=>jumpTp(1)}>下一处转折 ▶</button>
       </div>
      </div>
      <div class="tp-nav-body">
       <span><b>{activeTp.kindLabel}</b>{#if activeTp.winDelta!==null} · <em class:pos={activeTp.winDelta>=0} class:neg={activeTp.winDelta<0}>{winMetricNoun} {signedPct(activeTp.winDelta)}</em>{/if}</span>
       <span>你的选择：{activeTp.chosen} · Arkos 推荐：{activeTp.suggested}</span>
      </div>
     </section>
    {/if}

    {#if analysis.keyMoments?.length}
     <section class="review-block">
      <h3>关键转折点与高光回合（精选 {analysis.keyMoments.length} 处）</h3>
      <div class="moments-list">
       {#each analysis.keyMoments as m}
        {@const mIds=extractCardIds(m.chosen+' '+m.suggested)}
        <article class="moment-card kind-{m.kind}">
         <div class="moment-head">
          <div class="moment-left">
           <span class="moment-badge">{m.kindLabel}</span>
           <button class="replay-link" disabled={busy} on:click={()=>inspect(m.seq)}>回合 {m.turn} · 事件 {m.seq}（回放）</button>
           <small>{m.phase} · {m.category}</small>
          </div>
          <span class="moment-delta" class:pos={m.winDelta>=0} class:neg={m.winDelta<0}>
           {winMetricNoun} {m.winBefore.toFixed(1)}% → {m.winAfter.toFixed(1)}% ({signedPct(m.winDelta)})
          </span>
         </div>
         <div class="moment-compare">
          <div><small>你的选择（{#if m.choiceRank}AI 第 {m.choiceRank}/{m.numOpts||'?'} 选 · {/if}策略概率 {m.actualProb.toFixed(1)}%）</small><strong>{m.chosen}</strong></div>
          <div><small>AI 一选（策略概率 {m.bestProb.toFixed(1)}%）</small><strong>{m.suggested}</strong></div>
         </div>
         {#if mIds.length}<div class="hint-cards">{#each mIds as cid}{@const card=resolveCard(cid)}{#if card}<span class="hint-card-chip" use:cardHover={card}>#{card.id} {card.name}</span>{/if}{/each}</div>{/if}
         <p class="moment-takeaway">{m.takeaway}</p>
        </article>
       {/each}
      </div>
     </section>
    {/if}

    <details class="raw-entries-drawer">
     <summary>展开查看全部 {analysis.decisions} 步逐条决策流水（点击事件可回放）</summary>
     <p class="explanation">此折叠区仅作查证参考；策略概率差反映与模型直出策略的偏好差异，不等同于实际失分。</p>
     {#each analysis.entries||[] as entry}
      {@const entryIds=extractCardIds(entry.chosen+' '+entry.suggested)}
      <article>
       <div class="entry-title">
        <button class="replay-link" disabled={busy} on:click={()=>inspect(entry.seq)}>事件 {entry.seq} · 回合 {entry.turn}</button>
        <span>{entry.rating}{#if entry.winDelta!==undefined} · {winMetricNoun} {signedPct(entry.winDelta)}{/if}</span>
       </div>
       <dl><dt>实际选择</dt><dd>{entry.chosen}</dd><dt>建议选择</dt><dd>{entry.suggested}</dd><dt>估值差距</dt><dd>{number(entry.gap)}（不是实际失分）</dd></dl>
       {#if entryIds.length}<div class="hint-cards">{#each entryIds as cid}{@const card=resolveCard(cid)}{#if card}<span class="hint-card-chip" use:cardHover={card}>#{card.id} {card.name}</span>{/if}{/each}</div>{/if}
       <ul>{#each entry.reasons||[] as reason}<li>{reason}</li>{/each}</ul>
      </article>
     {:else}<p>本局没有可展示的决策评价。</p>{/each}
    </details>
   {/if}
  </div>
 </div>
{/if}

<style>
 .training-tools{display:flex;flex:none;flex-wrap:nowrap;gap:6px;align-items:center;font-size:12px;margin:0;color:#345449;white-space:nowrap;max-width:100%}.training-tools:empty{display:none}
 @media(max-width:1180px){.training-tools{flex:0 1 auto;flex-wrap:wrap;white-space:normal;min-width:0}}
 .training-tools button,.training-panel button,.bot-budget-select,.bot-compute-select{min-width:0;min-height:30px;padding:5px 10px;border:1px solid #8aab9c;border-radius:5px;background:#edf2e4;color:#345449;font:inherit;cursor:pointer}
 .training-tools button,.bot-budget-select,.bot-compute-select{height:27px;min-height:27px;padding:2px 8px;font-size:11px;max-width:100%;box-sizing:border-box}.bot-budget-select,.bot-compute-select{padding:0 6px;min-width:0;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
 .training-tools .bot-status,.training-tools>.bot-problem{max-width:240px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
 .training-tools button:disabled,.training-panel button:disabled,.bot-budget-select:disabled,.bot-compute-select:disabled{opacity:.5;cursor:default}
 .bot-status{padding:4px 8px;border-radius:4px;background:#e5edda;font-variant-numeric:tabular-nums}.bot-problem{color:#993f27;overflow-wrap:anywhere}
 .training-panel{position:fixed;z-index:1800;top:6vh;left:50%;transform:translateX(-50%);width:min(680px,calc(100vw - 24px));max-height:86vh;display:flex;flex-direction:column;background:#fffdf2;color:#345449;border:1px solid #779b87;border-radius:10px;box-shadow:0 14px 60px #183a4566;font-size:13px}
 .training-panel.analysis-wide{width:min(880px,calc(100vw - 20px))}
 .training-panel header{display:flex;align-items:center;justify-content:space-between;padding:11px 16px;border-bottom:1px solid #ced9c7}
 .training-panel h2{font-size:17px;margin:0;color:#214235}
 .panel-content{padding:10px 16px 18px;overflow:auto;line-height:1.6}
 .metadata{font-size:12px;color:#617568;margin:0 0 8px}
 .hint-meta-bar{display:flex;flex-wrap:wrap;gap:5px 6px;margin:0 0 10px}
 .hm-pill{display:inline-flex;align-items:center;padding:2px 8px;border-radius:999px;border:1px solid #c6d5be;background:#edf3e5;color:#2c4d3e;font-size:11.5px;line-height:1.3;font-variant-numeric:tabular-nums}
 .hm-pill.hm-model{background:#e3efe7;border-color:#98bca8;color:#1b4735;font-weight:600}
 .hm-pill.hm-searched{background:#e2eef4;border-color:#8eb4c5;color:#1e536d;font-weight:600}
 .hm-pill.hm-fast{background:#f2f5ea;color:#4a5e51}
 .hm-pill.hm-belief{background:#f1eaf8;border-color:#b8a0d2;color:#513275;font-weight:600}
 .hm-pill.hm-vobs{background:#eef6f0;border-color:#a5c7b2;color:#214f38}
 .entry-badges{display:inline-flex;flex-wrap:wrap;align-items:center;justify-content:flex-end;gap:4px 6px;font-size:11.5px;font-variant-numeric:tabular-nums}
 .entry-badges em{font-style:normal;padding:1px 6px;border-radius:999px;font-weight:600}
 .hm-search-stat{background:#dff0e6;color:#185a39}
 .hm-prior-stat{background:#e7f1f4;color:#2e6f8e}
 .explanation{background:#edf2e4;padding:8px 10px;border-radius:5px;font-size:12px}
 .outdated,.warning{background:#f7edd4;padding:8px;color:#7c5b28}
 .panel-content article{padding:12px 0;border-top:1px solid #d9e0cf}
 .hint-entry:hover{background:#f5f4e2;border-radius:6px;padding:12px 8px;margin:0 -8px}
 .hint-cards{display:flex;flex-wrap:wrap;gap:5px;margin:6px 0 0}
 .hint-card-chip{padding:2px 7px;border-radius:999px;border:1px solid #96ab99;background:#edf3e5;font-size:11px;color:#2c4d3e;cursor:help}
 .entry-title{display:flex;align-items:center;justify-content:space-between;gap:12px}.entry-title span{font-size:12px;flex-shrink:0}
 .panel-content ul{padding-left:20px;margin:8px 0 0}.panel-content dl{display:grid;grid-template-columns:80px 1fr;gap:4px;margin:10px 0}.panel-content dt{color:#6b7765}.panel-content dd{margin:0}
 .training-panel .replay-link{font-size:12px;text-decoration:underline;border:0;background:transparent;padding:0;min-height:0;color:#1f5b46;font-weight:600}

 /* Overview & KPIs */
 .review-overview{background:#f3f7ec;border:1px solid #c6d5be;border-radius:8px;padding:12px;margin-bottom:14px}
 .verdict-row{display:flex;gap:12px;align-items:flex-start}
 .grade-badge{flex:none;width:48px;height:48px;border-radius:10px;display:grid;place-items:center;font-size:20px;font-weight:800;letter-spacing:-.5px;color:#fff;box-shadow:0 3px 10px #18302426}
 .grade-s-plus{background:linear-gradient(135deg,#0c5e3e,#d89d24);box-shadow:0 3px 12px #b6841c44}
 .grade-s{background:linear-gradient(135deg,#15734b,#2ba06b)}
 .grade-s-minus{background:linear-gradient(135deg,#25825d,#43ad7e)}
 .grade-a-plus{background:linear-gradient(135deg,#176570,#2a939e)}
 .grade-a{background:linear-gradient(135deg,#286888,#3f8bb0)}
 .grade-a-minus{background:linear-gradient(135deg,#417693,#6298b5)}
 .grade-b-plus{background:linear-gradient(135deg,#617b32,#87a246)}
 .grade-b{background:linear-gradient(135deg,#aa7526,#ca933b)}
 .grade-b-minus{background:linear-gradient(135deg,#b56b2e,#d18845)}
 .grade-c{background:linear-gradient(135deg,#b45032,#d16e4b)}
 .grade-d{background:linear-gradient(135deg,#8d2f2e,#b34643)}
 .grade-f{background:linear-gradient(135deg,#4a2024,#6e2e34)}
 .rating-score-pill{font-size:11px;padding:1px 8px;border-radius:999px;background:#e4efe6;border:1px solid #9dbba5;color:#1f4f3c;font-weight:700;font-variant-numeric:tabular-nums}
 .rating-pillars{display:flex;flex-wrap:wrap;align-items:center;gap:5px 8px;margin-top:6px;font-size:11px;color:#4a5e52;font-variant-numeric:tabular-nums}
 .rating-pillars span{padding:1px 7px;border-radius:4px;background:#fffef8;border:1px solid #d5e0cd}
 .rating-pillars b{color:#1d3f31;font-weight:700}
 .rating-cap-note{font-style:normal;font-size:10.5px;color:#8c4a27}
 .verdict-copy{min-width:0;flex:1}
 .verdict-headline{display:flex;flex-wrap:wrap;align-items:center;gap:8px;margin-bottom:4px}
 .verdict-headline strong{font-size:15px;color:#1d3b2f}
 .score-win{font-size:11px;padding:1px 7px;border-radius:999px;background:#daf0e2;color:#1a6741;font-weight:700}
 .score-gap{font-size:11px;padding:1px 7px;border-radius:999px;background:#f6e2dc;color:#9b3727;font-weight:600}
 .verdict-copy p{margin:0;font-size:12.5px;color:#334a3f}
 .kpi-grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:8px;margin-top:10px}
 .kpi-card{background:#fffef8;border:1px solid #d5e0cd;border-radius:6px;padding:7px 9px;display:flex;flex-direction:column;gap:2px}
 .kpi-card.kpi-accent{background:#eef8f2;border-color:#a5ceb8}
 .kpi-unit{font-size:11px;font-weight:500;color:#5c7566}
 .kpi-card small{font-size:11px;color:#627565}.kpi-card b{font-size:15px;color:#1f3f32;font-variant-numeric:tabular-nums}.kpi-card span{font-size:10.5px;color:#6f8070}
 .go-quality-box{margin-top:9px;background:#fffef8;border:1px solid #d5e0cd;border-radius:6px;padding:8px 10px}
 .go-quality-head{display:flex;flex-wrap:wrap;justify-content:space-between;align-items:baseline;gap:6px;margin-bottom:6px;font-size:11.5px;color:#234436}
 .go-quality-head small{font-size:11px;color:#5d7061;font-variant-numeric:tabular-nums}
 .go-quality-bar{display:flex;height:10px;border-radius:999px;overflow:hidden;background:#e6ede0;gap:1px}
 .q-seg{height:100%;transition:width .2s ease}
 .q-best{background:#1f8a58}.q-good{background:#66b984}.q-inacc{background:#e2b24a}.q-mistake{background:#df7d35}.q-blunder{background:#c54334}
 .go-quality-legend{display:flex;flex-wrap:wrap;gap:6px 14px;margin-top:6px;font-size:11px;color:#4f6456;font-variant-numeric:tabular-nums}
 .go-quality-legend span{display:inline-flex;align-items:center;gap:4px}
 .q-dot{display:inline-block;width:8px;height:8px;border-radius:50%}
 .phase-go-meta{font-size:11px;color:#476152;font-variant-numeric:tabular-nums}
 .phase-go-meta em{font-style:normal;font-weight:700}

 /* K-Line Chart */
 .kline-section{background:#fcfdf7;border:1px solid #cad6c2;border-radius:8px;padding:11px 12px;margin-bottom:14px}
 .section-bar{display:flex;flex-wrap:wrap;align-items:flex-start;justify-content:space-between;gap:8px;margin-bottom:6px}
 .section-bar h3,.review-block h3{margin:0;font-size:14px;color:#1e3f32}
 .section-bar small{display:block;font-size:11px;color:#657766;margin-top:2px}
 .chart-toggle{display:flex;gap:4px}
 .chart-toggle button{min-height:24px;padding:2px 8px;font-size:11px;border-radius:999px;background:#f2f5ea}
 .chart-toggle button.active{background:#285a47;border-color:#285a47;color:#fff;font-weight:600}
 .kline-legend{display:flex;flex-wrap:wrap;gap:12px;font-size:11px;color:#5a6c5d;margin-bottom:6px}
 .kline-legend span{display:inline-flex;align-items:center;gap:4px}
 .swatch{display:inline-block;width:10px;height:10px;border-radius:2px}
 .swatch.up{background:#238959}.swatch.down{background:#c54636}
 .swatch.brk{width:12px;height:0;border-top:2px dashed #c88d2c}.swatch.base{width:12px;height:0;border-top:1.5px dashed #5d7e92}
 .kline-wrap{width:100%;overflow-x:auto}
 .kline-svg{width:100%;min-width:520px;height:auto;display:block;user-select:none}
 .grid-line{stroke:#e4eadc;stroke-width:1}
 .base-line{stroke:#5d7e92;stroke-width:1.2;stroke-dasharray:5 4;opacity:.8}
 .break-line{stroke:#d19834;stroke-width:1.1;stroke-dasharray:3 3;opacity:.75}
 .break-label{font-size:9.5px;fill:#9c6b17;font-weight:600}
 .axis-y{font-size:10px;fill:#667869;text-anchor:end;font-variant-numeric:tabular-nums}
 .axis-x{font-size:10px;fill:#566a5c;text-anchor:middle;font-variant-numeric:tabular-nums}
 .kline-trend-ghost{fill:none;stroke:#386958;stroke-width:1.3;opacity:.38}
 .line-area{fill:#2b8c601f}
 .line-stroke{fill:none;stroke:#247a53;stroke-width:2.2}
 .hit-band{fill:transparent;cursor:pointer}
 .candle-col.hovered .hit-band{fill:#2c6b5214}
 .wick{stroke-width:1.4;stroke-linecap:round}.wick.up{stroke:#1d7c50}.wick.down{stroke:#b83d2e}
 .body.up{fill:#269360;stroke:#196c45;stroke-width:.8}.body.down{fill:#ce4c3c;stroke:#9f3224;stroke-width:.8}
 .dot-pt.up{fill:#228757;stroke:#fff;stroke-width:1.2}.dot-pt.down{fill:#c74636;stroke:#fff;stroke-width:1.2}
 .tag-marker{font-size:9px;text-anchor:middle}.tag-marker.up{fill:#1c7a4d}.tag-marker.down{fill:#ba3c2d}
 .kline-hud{margin-top:6px;padding:7px 10px;border-radius:6px;background:#eef4e7;border:1px solid #d1dec9;font-size:11.5px;color:#2b473a;display:flex;flex-wrap:wrap;align-items:center;gap:6px 12px;min-height:20px;font-variant-numeric:tabular-nums}
 .kline-hud em{font-style:normal;font-weight:700}
 .hud-act{color:#415b4d}.hud-tip{margin-left:auto;font-size:11px;color:#2a6b50;font-weight:600}
 .pos{color:#1c7b4d!important}.neg{color:#ba3c2d!important}

 /* Phases */
 .review-block{margin-bottom:14px}
 .review-block h3{margin:0 0 8px}
 .phase-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(175px,1fr));gap:8px}
 .phase-card{background:#fafcf6;border:1px solid #d4dfcd;border-radius:7px;padding:9px 10px;display:flex;flex-direction:column;gap:4px}
 .phase-top{display:flex;justify-content:space-between;align-items:baseline;gap:6px}
 .phase-top strong{font-size:12.5px;color:#214235}.phase-top small{font-size:11px;color:#687a6a}
 .phase-nums{display:flex;justify-content:space-between;align-items:baseline;font-size:12px;font-variant-numeric:tabular-nums;color:#41584b}
 .phase-card p{margin:0;font-size:11.5px;color:#4a5e51;line-height:1.5}
 .phase-tags{display:flex;flex-wrap:wrap;gap:4px;margin-top:2px}
 .phase-tags span{font-size:10px;padding:1px 6px;border-radius:999px;background:#e8f0e2;color:#355645}

 /* Insights */
 .insights-cols{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px}
 .insight-col{background:#fafcf7;border:1px solid #d4dfcd;border-radius:7px;padding:9px 10px}
 .insight-col.good{border-top:3px solid #2b8a5d}.insight-col.improve{border-top:3px solid #c96a35}
 .insight-col h4,.cat-breakdown h4{margin:0 0 7px;font-size:12.5px;color:#244336}
 .insight-card{padding:6px 0;border-top:1px dashed #dde5d7}.insight-card:first-of-type{border-top:0;padding-top:0}
 .insight-head{display:flex;flex-wrap:wrap;justify-content:space-between;gap:4px 8px;margin-bottom:2px}
 .insight-head strong{font-size:12px;color:#1f3f32}.insight-head span{font-size:11px;color:#556b5d;background:#edf3e5;padding:1px 6px;border-radius:4px}
 .insight-card p{margin:0;font-size:11.5px;color:#485d50;line-height:1.5}
 .cat-breakdown{margin-top:10px;background:#fafcf7;border:1px solid #d4dfcd;border-radius:7px;padding:9px 11px}
 .cat-rows{display:flex;flex-direction:column;gap:6px}
 .cat-row{display:grid;grid-template-columns:108px 1fr auto;align-items:center;gap:8px;font-size:11.5px}
 .cat-name{color:#294639;font-weight:600;white-space:nowrap}
 .cat-bar-bg{height:8px;border-radius:999px;background:#e5ecde;overflow:hidden}
 .cat-bar-fill{height:100%;border-radius:999px;background:linear-gradient(90deg,#d89a3c,#c44d38)}
 .cat-stat{color:#5c6f60;font-size:11px;font-variant-numeric:tabular-nums;white-space:nowrap}

 /* Key Moments */
 .moments-list{display:flex;flex-direction:column;gap:8px}
 .moment-card{padding:10px 12px!important;border:1px solid #d3decc!important;border-radius:7px;background:#fffef8}
 .moment-card.kind-mistake{border-left:4px solid #c44636!important}
 .moment-card.kind-turning{border-left:4px solid #cf8d2c!important}
 .moment-card.kind-brilliant{border-left:4px solid #248858!important}
 .moment-head{display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:6px;margin-bottom:6px}
 .moment-left{display:flex;flex-wrap:wrap;align-items:center;gap:7px}
 .moment-left small{font-size:11px;color:#677869}
 .moment-badge{font-size:10.5px;font-weight:700;padding:2px 7px;border-radius:999px}
 .kind-mistake .moment-badge{background:#fae5e1;color:#9e3123}
 .kind-turning .moment-badge{background:#fbf0d9;color:#8c5d14}
 .kind-brilliant .moment-badge{background:#ddf3e7;color:#196a43}
 .moment-delta{font-size:11.5px;font-weight:700;font-variant-numeric:tabular-nums}
 .moment-compare{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:8px;background:#f5f8ee;padding:7px 9px;border-radius:5px;margin-bottom:5px}
 .moment-compare small{display:block;font-size:10.5px;color:#657766}.moment-compare strong{font-size:12px;color:#203f32}
 .moment-takeaway{margin:6px 0 0;font-size:12px;color:#3a5044;line-height:1.55}

 /* Collapsible Raw Entries */
 .tp-navigator{background:#f3f7ec;border:1px solid #c6d5be;border-radius:7px;padding:9px 11px}
 .tp-nav-head{display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:6px;margin-bottom:6px}
 .tp-nav-head h3{margin:0}
 .tp-nav-btns{display:flex;flex-wrap:wrap;gap:5px}
 .tp-nav-btns button{min-height:26px;padding:2px 8px;font-size:11.5px;font-weight:600}
 .tp-nav-body{display:flex;flex-direction:column;gap:3px;font-size:12px;color:#345449}
 .tp-nav-body em{font-style:normal;font-weight:700}
 .raw-entries-drawer{border:1px solid #d1dcc8;border-radius:7px;padding:8px 11px;background:#fafcf6}
 .raw-entries-drawer summary{cursor:pointer;font-size:12px;font-weight:600;color:#2c5243;user-select:none}
 .raw-entries-drawer[open] summary{margin-bottom:8px}

 @media(max-width:720px){
  .training-tools{width:100%;gap:5px}
  .training-tools button,.bot-budget-select,.bot-compute-select{height:32px;min-height:32px;font-size:12px;padding:3px 8px}
  .bot-budget-select{flex:1 1 160px;max-width:100%}
  .bot-compute-select{flex:0 1 auto;max-width:100%}
  .training-tools .bot-status,.training-tools>.bot-problem{max-width:100%;flex:1 1 100%}
  .training-panel,.training-panel.analysis-wide{top:max(8px,env(safe-area-inset-top));bottom:max(8px,env(safe-area-inset-bottom));left:8px;right:8px;transform:none;width:auto;max-height:none;border-radius:10px}
  .training-panel header{padding:10px 12px}
  .panel-content{padding:10px 12px calc(18px + env(safe-area-inset-bottom,0px))}
  .kline-wrap{-webkit-overflow-scrolling:touch}
  .kpi-grid{grid-template-columns:repeat(2,minmax(0,1fr))}
  .insights-cols,.moment-compare{grid-template-columns:1fr}
  .cat-row{grid-template-columns:86px 1fr;gap:4px 8px}
  .cat-stat{grid-column:1 / -1}
 }
</style>
