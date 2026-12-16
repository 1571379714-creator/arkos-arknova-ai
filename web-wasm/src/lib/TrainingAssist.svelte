<script lang="ts">
 import type {Envelope,ExerciseState,TrainingHint,TrainingAnalysis} from './types';
 type TrainingRoom=Envelope&{state?:ExerciseState};
 export let room:TrainingRoom;
 export let token='';
 export let busy=false;
 export let replaying=false;
 export let onreplay:(seq:number)=>void=()=>{};
 export let onroom:(room:TrainingRoom)=>void=()=>{};
 let panel:'hint'|'analysis'|null=null;
 let loading=false;
 let retrying=false;
 let error='';
 let hint:TrainingHint|null=null;
 let analysis:TrainingAnalysis|null=null;
 let identity='';
 $: state=room.state;
 $: currentIdentity=room.code+':'+room.you;
 $: if(identity!==currentIdentity){identity=currentIdentity;panel=null;hint=null;analysis=null;error=''}
 $: ownDecision=room.you>=0&&!!state&&state.phase!=='ended'&&!room.botSeats?.includes(room.you)&&(state.pending.length>0?state.pending[0].player===room.you:state.phase==='playing'&&state.active===room.you);
 $: canHint=ownDecision&&!busy&&!replaying;
 $: stale=!!hint&&(hint.seq!==room.seq||hint.player!==room.you);
 $: ended=state?.phase==='ended';
 async function request(path:string,body?:unknown){const response=await fetch(`/api/rooms/${room.code}/${path}`,{method:body===undefined?'GET':'POST',headers:{Authorization:`Bearer ${token}`,'Content-Type':'application/json'},...(body===undefined?{}:{body:JSON.stringify(body)})});const data=await response.json();if(!response.ok)throw Error(data.error||'请求失败');return data}
 async function load(kind:'hint'|'analysis'){
  if(room.you<0||loading||kind==='hint'&&!canHint||kind==='analysis'&&!ended)return;
  panel=kind;loading=true;error='';if(kind==='hint')hint=null;else analysis=null;
  const requestedIdentity=currentIdentity;
  try{const result=await request(kind);if(requestedIdentity!==currentIdentity)return;if(kind==='hint')hint=result;else analysis=result}catch(e){if(requestedIdentity===currentIdentity)error=String(e)}finally{loading=false}
 }
 async function retry(){if(!(room.isHost??room.you===0)||retrying||busy)return;retrying=true;error='';const requestedIdentity=currentIdentity;try{const next=await request('bots/retry',{});if(requestedIdentity===currentIdentity)onroom(next)}catch(e){if(requestedIdentity===currentIdentity)error=String(e)}finally{retrying=false}}
 function inspect(seq:number){panel=null;onreplay(Math.max(0,seq-1))}
 const number=(value:number)=>Number.isFinite(value)?value.toFixed(2):'—';
</script>

<svelte:window on:keydown={e=>{if(e.key==='Escape')panel=null}}/>
<div class="training-tools" aria-label="训练助手">
 {#if room.you>=0}<button disabled={loading||!canHint} title={replaying?'回到最新局面后查看提示':ownDecision?'查看当前决策的建议与原因':'轮到你作决策时可查看提示'} on:click={()=>load('hint')}>{loading&&panel==='hint'?'获取提示中…':'实时提示'}</button>{/if}
 {#if ended&&room.you>=0}<button disabled={loading||busy} on:click={()=>load('analysis')}>{loading&&panel==='analysis'?'评价中…':'赛后评价'}</button>{/if}
 {#if room.botStatus?.running}<span class="bot-status" role="status" title={(room.names[room.botStatus.player]||`第${room.botStatus.player+1}席机器人`)+' · 正在思考'}>{room.names[room.botStatus.player]||`第${room.botStatus.player+1}席机器人`} · 正在思考</span>{/if}
 {#if room.botStatus?.error}<span class="bot-problem" role="alert" title={room.botStatus.error}>机器人遇到问题：{room.botStatus.error}</span>{#if room.isHost??room.you===0}<button disabled={retrying||busy} on:click={retry}>{retrying?'重试中…':'重试机器人'}</button>{/if}{/if}
 {#if error&&!panel}<span class="bot-problem" role="alert" title={error}>{error}</span>{/if}
</div>

{#if panel}
 <div class="training-panel" role="dialog" aria-modal="false" aria-labelledby="training-title" tabindex="-1">
  <header><h2 id="training-title">{panel==='hint'?'实时提示':'赛后评价'}</h2><button aria-label="关闭训练面板" on:click={()=>panel=null}>关闭 ×</button></header>
  <div class="panel-content">
   {#if loading}<p role="status">正在评估，请稍候…</p>{/if}
   {#if error}<p class="bot-problem" role="alert">{error}</p>{/if}
   {#if panel==='hint'&&hint}
    <p class="metadata">回合 {hint.turn} · 事件 {hint.seq} · {hint.method}</p>
    {#if stale}<p class="outdated" role="status">局面已更新，这份提示已过期。</p><button disabled={!canHint||loading} on:click={()=>load('hint')}>获取当前局面提示</button>
    {:else}
     <p class="explanation">建议供你比较和判断，请按原有操作自行选择。估值用于比较候选决策，不代表实际得分。</p>
     {#each hint.warnings||[] as warning}<p class="warning">{warning}</p>{/each}
     {#each hint.recommendations||[] as recommendation,i}
      <article><div class="entry-title"><strong>{i+1}. {recommendation.label}</strong><span>估值 {number(recommendation.score)}</span></div><ul>{#each recommendation.reasons||[] as reason}<li>{reason}</li>{/each}</ul></article>
     {:else}<p>{hint.needsUndo?'当前无法支付毒费。请使用回合修订入口，重新选择带毒行动卡以清除毒液，或保留足够钱币支付毒费。':'当前局面没有可展示的建议。'}</p>{/each}
    {/if}
   {/if}
   {#if panel==='analysis'&&analysis}
    <p class="metadata">{analysis.name} · 已评估 {analysis.decisions} 次决策 · {analysis.method}</p>
    <p>{analysis.summary}</p><p class="explanation">估值差距反映评估方法对实际选择与建议的比较，不是实际失分。点击事件编号可回看该局面。</p>
    {#each analysis.entries||[] as entry}
     <article><div class="entry-title"><button class="replay-link" disabled={busy} on:click={()=>inspect(entry.seq)}>事件 {entry.seq} · 回合 {entry.turn}</button><span>{entry.rating}</span></div><dl><dt>实际选择</dt><dd>{entry.chosen}</dd><dt>建议选择</dt><dd>{entry.suggested}</dd><dt>估值差距</dt><dd>{number(entry.gap)}（不是实际失分）</dd></dl><ul>{#each entry.reasons||[] as reason}<li>{reason}</li>{/each}</ul></article>
    {:else}<p>本局没有可展示的决策评价。</p>{/each}
   {/if}
  </div>
 </div>
{/if}

<style>
 .training-tools{display:flex;flex:none;flex-wrap:nowrap;gap:6px;align-items:center;font-size:12px;margin:0;color:#345449;white-space:nowrap}.training-tools:empty{display:none}.training-tools button,.training-panel button{min-width:0;min-height:30px;padding:5px 10px;border:1px solid #8aab9c;border-radius:5px;background:#edf2e4;color:#345449;font:inherit;cursor:pointer}.training-tools button{height:27px;min-height:27px;padding:3px 9px;font-size:11px}.training-tools .bot-status,.training-tools>.bot-problem{max-width:220px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}.training-tools button:disabled,.training-panel button:disabled{opacity:.5;cursor:default}.bot-status{padding:4px 8px;border-radius:4px;background:#e5edda}.bot-problem{color:#993f27;overflow-wrap:anywhere}.training-panel{position:fixed;z-index:1800;top:8vh;left:50%;transform:translateX(-50%);width:min(680px,calc(100vw - 24px));max-height:82vh;display:flex;flex-direction:column;background:#fffdf2;color:#345449;border:1px solid #779b87;border-radius:10px;box-shadow:0 14px 60px #183a4566;font-size:14px}.training-panel header{display:flex;align-items:center;justify-content:space-between;padding:12px 16px;border-bottom:1px solid #ced9c7}.training-panel h2{font-size:18px;margin:0}.panel-content{padding:8px 16px 16px;overflow:auto;line-height:1.7}.metadata{font-size:12px;color:#617568}.explanation{background:#edf2e4;padding:10px;border-radius:5px;font-size:12px}.outdated,.warning{background:#f7edd4;padding:8px;color:#7c5b28}.panel-content article{padding:12px 0;border-top:1px solid #d9e0cf}.entry-title{display:flex;align-items:center;justify-content:space-between;gap:12px}.entry-title span{font-size:12px;flex-shrink:0}.panel-content ul{padding-left:20px;margin:8px 0 0}.panel-content dl{display:grid;grid-template-columns:80px 1fr;gap:4px;margin:10px 0}.panel-content dt{color:#6b7765}.panel-content dd{margin:0}.training-panel .replay-link{font-size:12px;text-decoration:underline;border:0;background:transparent;padding:0}
</style>
