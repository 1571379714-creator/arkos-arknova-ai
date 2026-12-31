<script lang="ts">
 import {onDestroy} from 'svelte';
 import type {Envelope,ExerciseState,TrainingHint,TrainingAnalysis,TrainingRecommendation} from './types';
 import {locale,t,trServer} from './i18n';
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
 let hintPreset='';
 let activeController:AbortController|null=null;

 const PRESET_CHOICES=[
  {id:'h2-fast',zh:'Arkos-H2 极速',en:'Arkos-H2 Fast'},
  {id:'h2-balanced',zh:'Arkos-H2 均衡',en:'Arkos-H2 Balanced'},
  {id:'h2-strong',zh:'Arkos-H2 强力',en:'Arkos-H2 Strong'},
  {id:'legacy-full',zh:'经典启发',en:'Legacy Easy'},
 ];

 $: state=room.state;
 $: currentIdentity=room.code+':'+room.you;
 $: if(!hintPreset&&room.botPreset){hintPreset=room.botPreset}
 $: effectiveHintPreset=hintPreset||room.botPreset||'h2-balanced';
 $: if(identity!==currentIdentity){
  identity=currentIdentity;
  cancelActiveRequest();
  panel=null;hint=null;analysis=null;error='';
  hintPreset=room.botPreset||'h2-balanced';
 }
 $: ownDecision=room.you>=0&&!!state&&state.phase!=='ended'&&!room.botSeats?.includes(room.you)&&(state.pending.length>0?state.pending[0].player===room.you:state.phase==='playing'&&state.active===room.you);
 $: canHint=ownDecision&&!busy&&!replaying;
 $: stale=!!hint&&(hint.seq!==room.seq||hint.player!==room.you);
 $: ended=state?.phase==='ended';

 function cancelActiveRequest(){
  if(activeController){
   try{activeController.abort()}catch{}
   activeController=null;
  }
  loading=false;
 }

 function closePanel(){
  cancelActiveRequest();
  panel=null;
 }

 onDestroy(()=>{
  cancelActiveRequest();
 });

 function isAbortErr(e:unknown):boolean{
  return !!e&&typeof e==='object'&&((e as {name?:string}).name==='AbortError'||/abort/i.test(String((e as {message?:string}).message||'')));
 }

 async function request(path:string,body?:unknown,signal?:AbortSignal){
  const response=await fetch(`/api/rooms/${room.code}/${path}`,{
   method:body===undefined?'GET':'POST',
   headers:{Authorization:`Bearer ${token}`,'Content-Type':'application/json'},
   ...(body===undefined?{}:{body:JSON.stringify(body)}),
   ...(signal?{signal}:{}),
  });
  const data=await response.json();
  if(!response.ok)throw Error(data.error||t($locale,'请求失败','Request failed'));
  return data;
 }

 async function load(kind:'hint'|'analysis'){
  if(room.you<0||(kind==='hint'&&!canHint)||(kind==='analysis'&&!ended))return;
  cancelActiveRequest();
  const controller=new AbortController();
  activeController=controller;
  panel=kind;loading=true;error='';
  if(kind==='hint')hint=null;else analysis=null;
  const requestedIdentity=currentIdentity;
  const lang=$locale;
  const path=kind==='hint'
   ?`hint?preset=${encodeURIComponent(effectiveHintPreset)}&lang=${encodeURIComponent(lang)}`
   :`analysis?lang=${encodeURIComponent(lang)}`;
  try{
   const result=await request(path,undefined,controller.signal);
   if(controller.signal.aborted||requestedIdentity!==currentIdentity)return;
   if(kind==='hint')hint=result;else analysis=result;
  }catch(e){
   if(isAbortErr(e)||controller.signal.aborted||requestedIdentity!==currentIdentity)return;
   error=e instanceof Error?e.message:String(e);
  }finally{
   if(activeController===controller){
    activeController=null;
    loading=false;
   }
  }
 }

 async function retry(){
  if(!(room.isHost??room.you===0)||retrying||busy)return;
  retrying=true;error='';
  const requestedIdentity=currentIdentity;
  try{
   const next=await request('bots/retry',{});
   if(requestedIdentity===currentIdentity)onroom(next);
  }catch(e){
   if(requestedIdentity===currentIdentity)error=e instanceof Error?e.message:String(e);
  }finally{
   retrying=false;
  }
 }

 function inspect(seq:number){closePanel();onreplay(Math.max(0,seq-1))}
 const number=(value:number)=>Number.isFinite(value)?value.toFixed(2):'—';

 type LayerRow={tag:'immediate'|'closure'|'plan2Turn'|'boundary';labelZh:string;labelEn:string;text:string};
 function structuredLayers(rec:TrainingRecommendation):{layers:LayerRow[];rest:string[]}{
  const layers:LayerRow[]=[];
  const L=rec.layers||{};
  const imm=L.immediate||rec.immediate;
  const cls=L.closure||rec.closure;
  const p2t=L.plan2Turn||rec.plan2Turn;
  const bnd=L.boundary||rec.boundary;
  if(imm)layers.push({tag:'immediate',labelZh:'首命令',labelEn:'Immediate',text:imm});
  if(cls)layers.push({tag:'closure',labelZh:'本回合闭环',labelEn:'Closure',text:cls});
  if(p2t)layers.push({tag:'plan2Turn',labelZh:'下回合衔接',labelEn:'2-Turn Plan',text:p2t});
  if(bnd)layers.push({tag:'boundary',labelZh:'边界/参考',labelEn:'Boundary',text:bnd});

  const rest:string[]=[];
  for(const raw of rec.reasons||[]){
   const s=String(raw||'').trim();
   if(!s)continue;
   const mImm=s.match(/^(?:【(?:首命令|立即)】|\[(?:Immediate|首命令)\])\s*[:：]?\s*(.+)$/i);
   if(mImm){layers.push({tag:'immediate',labelZh:'首命令',labelEn:'Immediate',text:mImm[1]});continue}
   const mCls=s.match(/^(?:【(?:本行动闭环|本回合闭环|闭环)】|\[(?:Action Closure|Closure|本行动闭环)\])\s*[:：]?\s*(.+)$/i);
   if(mCls){layers.push({tag:'closure',labelZh:'本行动闭环',labelEn:'Action Closure',text:mCls[1]});continue}
   const mP2=s.match(/^(?:【(?:下回合衔接|下回合|2回合)】|\[(?:Next-Turn Plan|2-Turn Plan|2-Turn|Plan2Turn)\])\s*[:：]?\s*(.+)$/i);
   if(mP2){layers.push({tag:'plan2Turn',labelZh:'下回合衔接',labelEn:'Next-Turn Plan',text:mP2[1]});continue}
   const mBnd=s.match(/^(?:【(?:边界与标尺|边界\/参考|边界|参考)】|\[(?:Boundary|边界与标尺)\])\s*[:：]?\s*(.+)$/i);
   if(mBnd){layers.push({tag:'boundary',labelZh:'边界与标尺',labelEn:'Boundary',text:mBnd[1]});continue}
   rest.push(s);
  }
  return {layers,rest};
 }
</script>

<svelte:window on:keydown={e=>{if(e.key==='Escape'&&panel)closePanel()}}/>
<div class="training-tools" aria-label={t($locale,'训练助手','AI Assistant')}>
 {#if room.you>=0}
  <button data-testid="training-live-hint-btn" disabled={loading&&panel==='hint'||!canHint} title={replaying?t($locale,'回到最新局面后查看提示','Exit replay to view hints'):ownDecision?t($locale,'查看当前决策的建议与原因','View recommendations for this decision'):t($locale,'轮到你作决策时可查看提示','Available on your turn')} on:click={()=>load('hint')}>
   {loading&&panel==='hint'?t($locale,'获取提示中…','Thinking…'):t($locale,'实时提示','Live Hint')}
  </button>
 {/if}
 {#if ended&&room.you>=0}
  <button data-testid="training-analysis-btn" disabled={loading&&panel==='analysis'||busy} on:click={()=>load('analysis')}>
   {loading&&panel==='analysis'?t($locale,'评价中…','Analyzing…'):t($locale,'赛后评价','Post-Game Review')}
  </button>
 {/if}
 {#if room.botStatus?.running}
  <span class="bot-status" role="status" title={(room.names[room.botStatus.player]||t($locale,`第${room.botStatus.player+1}席机器人`,`Bot P${room.botStatus.player+1}`))+t($locale,' · 正在思考',' · Thinking')}>
   {room.names[room.botStatus.player]||t($locale,`第${room.botStatus.player+1}席机器人`,`Bot P${room.botStatus.player+1}`)} · {t($locale,'正在思考','Thinking')}
  </span>
 {/if}
 {#if room.botStatus?.error}
  <span class="bot-problem" role="alert" title={room.botStatus.error}>{t($locale,'机器人遇到问题：','Bot issue: ')}{trServer(room.botStatus.error,$locale)}</span>
  {#if room.isHost??room.you===0}<button disabled={retrying||busy} on:click={retry}>{retrying?t($locale,'重试中…','Retrying…'):t($locale,'重试机器人','Retry Bot')}</button>{/if}
 {/if}
 {#if error&&!panel}<span class="bot-problem" role="alert" title={error}>{trServer(error,$locale)}</span>{/if}
</div>

{#if panel}
 <div class="training-panel" data-testid="training-panel" role="dialog" aria-modal="false" aria-labelledby="training-title" tabindex="-1">
  <header>
   <div class="panel-head-left">
    <h2 id="training-title">{panel==='hint'?t($locale,'实时提示','Live Hint'):t($locale,'赛后评价','Post-Game Review')}</h2>
    {#if panel==='hint'}
     <select class="hint-preset-select" aria-label={t($locale,'提示策略档位','Hint Preset')} bind:value={hintPreset} on:change={()=>{if(canHint)void load('hint')}}>
      {#each PRESET_CHOICES as opt (opt.id)}
       <option value={opt.id}>{$locale==='en'?opt.en:opt.zh}</option>
      {/each}
     </select>
    {/if}
   </div>
   <div class="panel-head-actions">
    {#if loading}
     <button type="button" class="cancel-btn" data-testid="training-cancel-btn" on:click={cancelActiveRequest}>{t($locale,'取消评估','Cancel')}</button>
    {/if}
    <button type="button" aria-label={t($locale,'关闭训练面板','Close panel')} on:click={closePanel}>{t($locale,'关闭 ×','Close ×')}</button>
   </div>
  </header>
  <div class="panel-content">
   {#if loading}<p role="status">{panel==='analysis'?t($locale,'正在后台 Worker 逐步评估整局决策（可随时点击取消）…','Evaluating match decisions in background Worker (click Cancel anytime)…'):t($locale,'正在后台 Worker 评估当前局面…','Evaluating position in background Worker…')}</p>{/if}
   {#if error}<p class="bot-problem" role="alert">{trServer(error,$locale)}</p>{/if}
   {#if panel==='hint'&&hint}
    <p class="metadata">{t($locale,`回合 ${hint.turn} · 事件 ${hint.seq} · ${hint.method}`,`Turn ${hint.turn} · Event ${hint.seq} · ${hint.method}`)}</p>
    {#if stale}
     <p class="outdated" role="status">{t($locale,'局面已更新，这份提示已过期。','Board changed; this hint is outdated.')}</p>
     <button disabled={!canHint||loading} on:click={()=>load('hint')}>{t($locale,'获取当前局面提示','Refresh Hint')}</button>
    {:else}
     <p class="explanation">{t($locale,'建议供你比较和判断，请按原有操作自行选择。估值采用 VP 等价标尺比较候选决策，不代表实际得分。','Suggestions are for comparison only. Scores use a VP-equivalent scale for ranking candidates and are not literal final points.')}</p>
     {#each hint.warnings||[] as warning}<p class="warning">{trServer(warning,$locale)}</p>{/each}
     {#each hint.recommendations||[] as recommendation,i}
      {@const parsed=structuredLayers(recommendation)}
      <article>
       <div class="entry-title">
        <strong>{i+1}. {trServer(recommendation.label,$locale)}</strong>
        <span class="score-pill">
         {#if typeof recommendation.winPct==='number' && Number.isFinite(recommendation.winPct)}
          <em>{(room.capacity??state?.players?.length??2)>=3?t($locale,'参考位次势','Ref Standing'):t($locale,'参考胜率','Ref Win')} {recommendation.winPct.toFixed(1)}% · </em>
         {/if}
         {t($locale,'估值','Score')} {number(recommendation.score)}
        </span>
       </div>
       {#if parsed.layers.length}
        <div class="layer-list">
         {#each parsed.layers as row}
          <div class="layer-row layer-{row.tag}">
           <span class="layer-tag">{$locale==='en'?row.labelEn:row.labelZh}</span>
           <span class="layer-text">{trServer(row.text,$locale)}</span>
          </div>
         {/each}
        </div>
       {/if}
       {#if parsed.rest.length}
        <ul>{#each parsed.rest as reason}<li>{trServer(reason,$locale)}</li>{/each}</ul>
       {/if}
      </article>
     {:else}
      <p>{hint.needsUndo?t($locale,'当前无法支付毒费。请使用回合修订入口，重新选择带毒行动卡以清除毒液，或保留足够钱币支付毒费。','Cannot pay venom penalty. Use Turn Revision to clear venom or keep enough money.'):t($locale,'当前局面没有可展示的建议。','No recommendations available for this position.')}</p>
     {/each}
    {/if}
   {/if}
   {#if panel==='analysis'&&analysis}
    <p class="metadata">{analysis.name} · {t($locale,`已评估 ${analysis.decisions} 次决策`,`${analysis.decisions} decisions analyzed`)} · {analysis.method}</p>
    <p>{trServer(analysis.summary,$locale)}</p>
    <p class="explanation">{t($locale,'估值差距反映评估方法对实际选择与建议的比较（VP 等价标尺），不是实际失分。点击事件编号可回看该局面。','Score gap compares your move against the AI suggestion (VP-equivalent scale), not literal points lost. Click an event to jump to replay.')}</p>
    {#each analysis.entries||[] as entry}
     <article>
      <div class="entry-title">
       <button class="replay-link" disabled={busy} on:click={()=>inspect(entry.seq)}>{t($locale,`事件 ${entry.seq} · 回合 ${entry.turn}`,`Event ${entry.seq} · Turn ${entry.turn}`)}</button>
       <span>{trServer(entry.rating,$locale)}</span>
      </div>
      <dl>
       <dt>{t($locale,'实际选择','Played')}</dt><dd>{trServer(entry.chosen,$locale)}</dd>
       <dt>{t($locale,'建议选择','Suggested')}</dt><dd>{trServer(entry.suggested,$locale)}</dd>
       <dt>{t($locale,'估值差距','Gap')}</dt><dd>{number(entry.gap)} {t($locale,'（VP 等价参考）','(VP-equiv ref)')}</dd>
      </dl>
      <ul>{#each entry.reasons||[] as reason}<li>{trServer(reason,$locale)}</li>{/each}</ul>
     </article>
    {:else}
     <p>{t($locale,'本局没有可展示的决策评价。','No decision evaluations available for this match.')}</p>
    {/each}
   {/if}
  </div>
 </div>
{/if}

<style>
 .training-tools{display:flex;flex:none;flex-wrap:nowrap;gap:6px;align-items:center;font-size:12px;margin:0;color:#345449;white-space:nowrap}.training-tools:empty{display:none}.training-tools button,.training-panel button,.hint-preset-select{min-width:0;min-height:30px;padding:5px 10px;border:1px solid #8aab9c;border-radius:5px;background:#edf2e4;color:#345449;font:inherit;cursor:pointer}.training-tools button{height:27px;min-height:27px;padding:3px 9px;font-size:11px}.training-tools .bot-status,.training-tools>.bot-problem{max-width:220px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}.training-tools button:disabled,.training-panel button:disabled{opacity:.5;cursor:default}.bot-status{padding:4px 8px;border-radius:4px;background:#e5edda}.bot-problem{color:#993f27;overflow-wrap:anywhere}.training-panel{position:fixed;z-index:1800;top:8vh;left:50%;transform:translateX(-50%);width:min(700px,calc(100vw - 24px));max-height:82vh;display:flex;flex-direction:column;background:#fffdf2;color:#345449;border:1px solid #779b87;border-radius:10px;box-shadow:0 14px 60px #183a4566;font-size:14px}.training-panel header{display:flex;align-items:center;justify-content:space-between;gap:10px;padding:12px 16px;border-bottom:1px solid #ced9c7}.panel-head-left{display:flex;align-items:center;gap:10px;min-width:0}.panel-head-actions{display:flex;align-items:center;gap:6px;flex:none}.hint-preset-select{font-size:12px;min-height:28px;padding:3px 8px;background:#f7faef}.cancel-btn{background:#fbeae4!important;border-color:#d4998a!important;color:#8c3222!important}.training-panel h2{font-size:18px;margin:0}.panel-content{padding:8px 16px 16px;overflow:auto;line-height:1.7}.metadata{font-size:12px;color:#617568}.explanation{background:#edf2e4;padding:10px;border-radius:5px;font-size:12px}.outdated,.warning{background:#f7edd4;padding:8px;color:#7c5b28;border-radius:5px}.panel-content article{padding:12px 0;border-top:1px solid #d9e0cf}.entry-title{display:flex;align-items:center;justify-content:space-between;gap:12px}.entry-title span{font-size:12px;flex-shrink:0}.score-pill em{font-style:normal;color:#2c664a;font-weight:600}.layer-list{display:grid;gap:5px;margin-top:8px}.layer-row{display:flex;align-items:baseline;gap:8px;font-size:12.5px;line-height:1.5;padding:4px 8px;border-radius:5px;background:#f4f7ec}.layer-row.layer-plan2Turn{background:#eef5f7}.layer-row.layer-boundary{background:#f8f3e4}.layer-tag{flex:none;font-size:10.5px;font-weight:700;padding:1px 6px;border-radius:999px;background:#dbe8d6;color:#234e39}.layer-plan2Turn .layer-tag{background:#d4e7ee;color:#1d4d61}.layer-boundary .layer-tag{background:#ede0bc;color:#6f5018}.layer-text{min-width:0;color:#2c463b}.panel-content ul{padding-left:20px;margin:8px 0 0}.panel-content dl{display:grid;grid-template-columns:80px 1fr;gap:4px;margin:10px 0}.panel-content dt{color:#6b7765}.panel-content dd{margin:0}.training-panel .replay-link{font-size:12px;text-decoration:underline;border:0;background:transparent;padding:0}
</style>
