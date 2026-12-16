<script lang="ts">
 import {onDestroy,onMount} from 'svelte';
 import {cardHover} from './card-hover';
 import type {ReferenceCard} from './reference-types';
 import {
  COMPUTE_MODE_OPTIONS,
  STANDARD_BUDGET_OPTIONS,
  gen4BudgetOptions,
  isGen4TitanEligible,
  normalizeBudgetForMode,
 } from './room-options';
 import type {Envelope,ExerciseState,TrainingHint,TrainingAnalysis} from './types';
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
 let loading=false;
 let retrying=false;
 let changingBudget=false;
 let error='';
 let hint:TrainingHint|null=null;
 let analysis:TrainingAnalysis|null=null;
 let identity='';
 let nowMs=Date.now();
 let clockSkewMs=0;
 let lastServerStamp=0;
 $: state=room.state;
 $: currentIdentity=room.code+':'+room.you;
 $: if(identity!==currentIdentity){identity=currentIdentity;panel=null;hint=null;analysis=null;error='';onhighlight(null)}
 $: if(room.botStatus?.serverNow&&room.botStatus.serverNow!==lastServerStamp){lastServerStamp=room.botStatus.serverNow;clockSkewMs=room.botStatus.serverNow-Date.now()}
 $: botElapsed=room.botStatus?.running&&room.botStatus.startedAt?Math.max(0,(nowMs+clockSkewMs-room.botStatus.startedAt)/1000):0;
 $: gen4Eligible=isGen4TitanEligible(room.capacity,room.options,state);
 $: effectiveCompute=room.botCompute==='cpu'?'cpu':'gpu';
 $: budgetOptions=gen4Eligible?gen4BudgetOptions(effectiveCompute):STANDARD_BUDGET_OPTIONS;
 $: effectiveBudget=normalizeBudgetForMode(room.botBudget,gen4Eligible);
 $: canChangeBudget=room.engine==='python'&&(room.botSeats?.length||0)>0&&room.you>=0&&!replaying&&!ended;
 let timer:ReturnType<typeof setInterval>|undefined;
 onMount(()=>{timer=setInterval(()=>{if(room.botStatus?.running)nowMs=Date.now()},100)});
 onDestroy(()=>{if(timer)clearInterval(timer);onhighlight(null)});
 $: ownDecision=room.you>=0&&!!state&&state.phase!=='ended'&&!room.botSeats?.includes(room.you)&&(state.pending.length>0?state.pending[0].player===room.you:state.phase==='playing'&&state.active===room.you);
 $: canHint=ownDecision&&!busy&&!replaying;
 $: stale=!!hint&&(hint.seq!==room.seq||hint.player!==room.you);
 $: ended=state?.phase==='ended';
 async function request(path:string,body?:unknown){const response=await fetch(`/api/rooms/${room.code}/${path}`,{method:body===undefined?'GET':'POST',headers:{Authorization:`Bearer ${token}`,'Content-Type':'application/json'},...(body===undefined?{}:{body:JSON.stringify(body)})});const data=await response.json();if(!response.ok)throw Error(data.error||'请求失败');return data}
 async function load(kind:'hint'|'analysis'){
  if(room.you<0||loading||kind==='hint'&&!canHint||kind==='analysis'&&!ended)return;
  panel=kind;loading=true;error='';onhighlight(null);if(kind==='hint')hint=null;else analysis=null;
  const requestedIdentity=currentIdentity;
  try{const result=await request(kind);if(requestedIdentity!==currentIdentity)return;if(kind==='hint')hint=result;else analysis=result}catch(e){if(requestedIdentity===currentIdentity)error=String(e)}finally{loading=false}
 }
 async function setBotSetting(payload:{budget?:string;compute?:string}){
  if(!canChangeBudget||changingBudget)return;
  changingBudget=true;error='';
  const requestedIdentity=currentIdentity;
  try{const next=await request('bot-budget',payload);if(requestedIdentity===currentIdentity)onroom(next)}catch(e){if(requestedIdentity===currentIdentity)error=String(e)}finally{changingBudget=false}
 }
 async function retry(){if(!(room.isHost??room.you===0)||retrying||busy)return;retrying=true;error='';const requestedIdentity=currentIdentity;try{const next=await request('bots/retry',{});if(requestedIdentity===currentIdentity)onroom(next)}catch(e){if(requestedIdentity===currentIdentity)error=String(e)}finally{retrying=false}}
 function inspect(seq:number){panel=null;onhighlight(null);onreplay(Math.max(0,seq-1))}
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
 function closePanel(){panel=null;onhighlight(null)}
 const number=(value:number)=>Number.isFinite(value)?value.toFixed(2):'—';
</script>

<svelte:window on:keydown={e=>{if(e.key==='Escape')closePanel()}}/>
<div class="training-tools" aria-label="训练助手">
 {#if room.you>=0}<button disabled={loading||!canHint} title={replaying?'回到最新局面后查看提示':ownDecision?'查看当前决策的建议与原因':'轮到你作决策时可查看提示'} on:click={()=>load('hint')}>{loading&&panel==='hint'?'获取提示中…':'实时提示'}</button>{/if}
 {#if ended&&room.you>=0}<button disabled={loading||busy} on:click={()=>load('analysis')}>{loading&&panel==='analysis'?'评价中…':'赛后评价'}</button>{/if}
 {#if canChangeBudget}<select class="bot-budget-select" aria-label="AI思考深度" title={gen4Eligible?(effectiveCompute==='cpu'?'Arkos 1.8 (Map0 3B / 10图 Map*-Pro 1B) + MacroSearch v4.3 纯 CPU 单步参考：low 无搜索 / medium macrofast 约 0.5–1.5s / high macropro 约 10–20s / max studentT_v64 约 30–60s / ultra Gen4_Titan 约 40–90s':'Arkos 1.8 (Map0 3B / 10图 Map*-Pro 1B) + MacroSearch v4.3 GPU 单步参考：low 无搜索 / medium macrofast <0.05s / high macropro ~0.3–0.6s / max studentT_v64 ~0.8–1.5s / ultra Gen4_Titan ~0.6–1.5s'):'调整 2–4 人局通用 Arkos 1.9 Universal 600M + MacroSearch v4.3 / v4.3-MP 搜索深度'} value={effectiveBudget} disabled={busy||changingBudget} on:change={e=>setBotSetting({budget:e.currentTarget.value})}>{#each budgetOptions as opt (opt.value)}<option value={opt.value}>{opt.label}</option>{/each}</select><select class="bot-compute-select" aria-label="AI算力模式" title="切换 GPU boost (WSL2 ROCm) 或 纯 CPU 推理" value={effectiveCompute} disabled={busy||changingBudget} on:change={e=>setBotSetting({compute:e.currentTarget.value})}>{#each COMPUTE_MODE_OPTIONS as opt (opt.value)}<option value={opt.value}>{opt.value==='gpu'?'GPU boost':'纯 CPU'}</option>{/each}</select>{/if}
 {#if room.botStatus?.running}<span class="bot-status" role="status" title={(room.names[room.botStatus.player]||`第${room.botStatus.player+1}席机器人`)+' · 正在思考'}>{room.names[room.botStatus.player]||`第${room.botStatus.player+1}席机器人`} · 正在思考{botElapsed>0?` ${botElapsed.toFixed(1)}s`:''}</span>{/if}
 {#if room.botStatus?.error}<span class="bot-problem" role="alert" title={room.botStatus.error}>机器人遇到问题：{room.botStatus.error}</span>{#if room.isHost??room.you===0}<button disabled={retrying||busy} on:click={retry}>{retrying?'重试中…':'重试机器人'}</button>{/if}{/if}
 {#if error&&!panel}<span class="bot-problem" role="alert" title={error}>{error}</span>{/if}
</div>

{#if panel}
 <div class="training-panel" role="dialog" aria-modal="false" aria-labelledby="training-title" tabindex="-1">
  <header><h2 id="training-title">{panel==='hint'?'实时提示':'赛后评价'}</h2><button aria-label="关闭训练面板" on:click={closePanel}>关闭 ×</button></header>
  <div class="panel-content">
   {#if loading}<p role="status">正在评估，请稍候…</p>{/if}
   {#if error}<p class="bot-problem" role="alert">{error}</p>{/if}
   {#if panel==='hint'&&hint}
    <p class="metadata">回合 {hint.turn} · 事件 {hint.seq} · {hint.method}</p>
    {#if stale}<p class="outdated" role="status">局面已更新，这份提示已过期。</p><button disabled={!canHint||loading} on:click={()=>load('hint')}>获取当前局面提示</button>
    {:else}
     <p class="explanation">建议供你比较和判断，请按原有操作自行选择。悬停建议条可高亮对应桌面目标或卡牌。</p>
     {#each hint.warnings||[] as warning}<p class="warning">{warning}</p>{/each}
     {#each hint.recommendations||[] as recommendation,i}
      {@const ids=extractCardIds(recommendation.label)}
      <article class="hint-entry" on:mouseenter={()=>onhighlight(recHighlight(recommendation))} on:mouseleave={()=>onhighlight(null)}>
       <div class="entry-title"><strong>{i+1}. {recommendation.label}</strong><span>估值 {number(recommendation.score)}</span></div>
       {#if ids.length}<div class="hint-cards">{#each ids as cid}{@const card=resolveCard(cid)}{#if card}<span class="hint-card-chip" use:cardHover={card}>#{card.id} {card.name}</span>{/if}{/each}</div>{/if}
       <ul>{#each recommendation.reasons||[] as reason}<li>{reason}</li>{/each}</ul>
      </article>
     {:else}<p>{hint.needsUndo?'当前无法支付毒费。请使用回合修订入口，重新选择带毒行动卡以清除毒液，或保留足够钱币支付毒费。':'当前局面没有可展示的建议。'}</p>{/each}
    {/if}
   {/if}
   {#if panel==='analysis'&&analysis}
    <p class="metadata">{analysis.name} · 已评估 {analysis.decisions} 次决策 · {analysis.method}</p>
    <p>{analysis.summary}</p><p class="explanation">估值差距反映评估方法对实际选择与建议的比较，不是实际失分。点击事件编号可回看该局面。</p>
    {#each analysis.entries||[] as entry}
     {@const entryIds=extractCardIds(entry.chosen+' '+entry.suggested)}
     <article>
      <div class="entry-title"><button class="replay-link" disabled={busy} on:click={()=>inspect(entry.seq)}>事件 {entry.seq} · 回合 {entry.turn}</button><span>{entry.rating}</span></div>
      <dl><dt>实际选择</dt><dd>{entry.chosen}</dd><dt>建议选择</dt><dd>{entry.suggested}</dd><dt>估值差距</dt><dd>{number(entry.gap)}（不是实际失分）</dd></dl>
      {#if entryIds.length}<div class="hint-cards">{#each entryIds as cid}{@const card=resolveCard(cid)}{#if card}<span class="hint-card-chip" use:cardHover={card}>#{card.id} {card.name}</span>{/if}{/each}</div>{/if}
      <ul>{#each entry.reasons||[] as reason}<li>{reason}</li>{/each}</ul>
     </article>
    {:else}<p>本局没有可展示的决策评价。</p>{/each}
   {/if}
  </div>
 </div>
{/if}

<style>
 .training-tools{display:flex;flex:none;flex-wrap:nowrap;gap:6px;align-items:center;font-size:12px;margin:0;color:#345449;white-space:nowrap;max-width:100%}.training-tools:empty{display:none}
 @media(max-width:1180px){.training-tools{flex:0 1 auto;flex-wrap:wrap;white-space:normal;min-width:0}}.training-tools button,.training-panel button,.bot-budget-select,.bot-compute-select{min-width:0;min-height:30px;padding:5px 10px;border:1px solid #8aab9c;border-radius:5px;background:#edf2e4;color:#345449;font:inherit;cursor:pointer}.training-tools button,.bot-budget-select,.bot-compute-select{height:27px;min-height:27px;padding:2px 8px;font-size:11px}.bot-budget-select,.bot-compute-select{padding:0 6px}.training-tools .bot-status,.training-tools>.bot-problem{max-width:240px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}.training-tools button:disabled,.training-panel button:disabled,.bot-budget-select:disabled,.bot-compute-select:disabled{opacity:.5;cursor:default}.bot-status{padding:4px 8px;border-radius:4px;background:#e5edda;font-variant-numeric:tabular-nums}.bot-problem{color:#993f27;overflow-wrap:anywhere}.training-panel{position:fixed;z-index:1800;top:8vh;left:50%;transform:translateX(-50%);width:min(680px,calc(100vw - 24px));max-height:82vh;display:flex;flex-direction:column;background:#fffdf2;color:#345449;border:1px solid #779b87;border-radius:10px;box-shadow:0 14px 60px #183a4566;font-size:14px}.training-panel header{display:flex;align-items:center;justify-content:space-between;padding:12px 16px;border-bottom:1px solid #ced9c7}.training-panel h2{font-size:18px;margin:0}.panel-content{padding:8px 16px 16px;overflow:auto;line-height:1.7}.metadata{font-size:12px;color:#617568}.explanation{background:#edf2e4;padding:10px;border-radius:5px;font-size:12px}.outdated,.warning{background:#f7edd4;padding:8px;color:#7c5b28}.panel-content article{padding:12px 0;border-top:1px solid #d9e0cf}.hint-entry:hover{background:#f5f4e2;border-radius:6px;padding:12px 8px;margin:0 -8px}.hint-cards{display:flex;flex-wrap:wrap;gap:5px;margin:6px 0 0}.hint-card-chip{padding:2px 7px;border-radius:999px;border:1px solid #96ab99;background:#edf3e5;font-size:11px;color:#2c4d3e;cursor:help}.entry-title{display:flex;align-items:center;justify-content:space-between;gap:12px}.entry-title span{font-size:12px;flex-shrink:0}.panel-content ul{padding-left:20px;margin:8px 0 0}.panel-content dl{display:grid;grid-template-columns:80px 1fr;gap:4px;margin:10px 0}.panel-content dt{color:#6b7765}.panel-content dd{margin:0}.training-panel .replay-link{font-size:12px;text-decoration:underline;border:0;background:transparent;padding:0}
</style>
