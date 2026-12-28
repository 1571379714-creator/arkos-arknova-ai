<script lang="ts">
 import {onMount} from 'svelte';
 import LiveZoo from '$lib/LiveZoo.svelte';
 import TableCard from '$lib/TableCard.svelte';
 import CardHover from '$lib/CardHover.svelte';
 import CardRules from '$lib/CardRules.svelte';
 import VisualStyleSwitch from '$lib/VisualStyleSwitch.svelte';
 import LocaleSwitch from '$lib/LocaleSwitch.svelte';
 import {locale,t,mapNameL} from '$lib/i18n';
 import {initializeVisualStyle} from '$lib/visual-style';
 import GameIcon from '$lib/GameIcon.svelte';
 import {label, type State, type Catalog, type Player} from '$lib/types';
 import type {MapDefinition} from '$lib/map-types';
 import type {ReferenceDeck, ReferenceCard} from '$lib/reference-types';
 import {liveScore} from '$lib/live-score';
 import './training.css';

 type TrainingState=State&{board?:Catalog['board'];ruleset?:string};
 type TrainingFrame={[key:string]:any;id:string;seed:number;ruleset:string;map:string;policySeat:number;step:number;updatedAt:string;finished:boolean;error?:string;views:TrainingState[]};
 type TrainingData={selfplay?:Record<string,any>;observer?:Record<string,any>;status:Record<string,any>;summary:Record<string,any>;continuous?:Record<string,any>;direction?:Record<string,any>;snapshots:TrainingFrame[];recentGames:Record<string,any>[];updatedAt:string;experiment:string};
 let data:TrainingData|null=null, loading=true, error='', assetsError='';
 let library:ReferenceDeck|null=null, maps:MapDefinition[]=[], catalog:Catalog|null=null;
 let refresh=()=>{};
 let autoRun=true;
 let selectedRun='', detailFrame:TrainingFrame|null=null, cursor=-1, playing=false, showAll=false;
 let selectedId='', seat=0, following=true, autoSelect=true, frozen:TrainingFrame|null=null;
 let cardTab:'hand'|'animal'|'sponsor'|'market'='hand', detail:ReferenceCard|null=null;
 let now=Date.now(), connectedAt=0;
 let selfplayBusy=false, selfplayError='', selfplayPlayers=2, selfplayMap='0', selfplayRuleset='marine', selfplayCards='draft';
 async function controlSelfplay(action:'start'|'stop'){
  if(selfplayBusy)return;selfplayBusy=true;selfplayError='';
  try{
   const response=await fetch('/api/selfplay/'+action,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(action==='stop'?{}:{players:selfplayPlayers,map:selfplayMap,ruleset:selfplayRuleset,actionCards:selfplayRuleset==='base'?'base':selfplayCards})});
   const result=await response.json();if(!response.ok)throw new Error(result.error||'自战操作失败');
   following=true;autoSelect=true;refresh();
  }catch(e){selfplayError=e instanceof Error?e.message:String(e)}finally{selfplayBusy=false;}
 }
 const number=(value:unknown,digits=0)=>typeof value==='number'&&Number.isFinite(value)?value.toLocaleString('zh-CN',{maximumFractionDigits:digits}):'—';
 const pick=(source:Record<string,any>|undefined,...keys:string[])=>{for(const key of keys)if(source?.[key]!==undefined&&source[key]!==null)return source[key];return undefined};
 const time=(value:string|undefined)=>value&&Number.isFinite(Date.parse(value))?new Date(value).toLocaleTimeString('zh-CN',{hour12:false}):'—';
 const score=(p:Player,phase:string)=>phase==='ended'?p.score:liveScore(p.appeal,p.conservation);
 const ownTurns=(p:Player)=>(p as Player&{turnsTaken?:number}).turnsTaken;
 const short=(id:string)=>id.replace(/^game[-_:]?/,'');
 const phases:Record<string,string>={setup:'准备',actionDraft:'行动卡轮抽',playing:'对局中',ended:'已结束',finished:'已结束',gameOver:'已结束',finalScoring:'终局计分'};
 $: frames=data?.snapshots||[];
 $: liveFrame=detailFrame?.id===selectedId?detailFrame:frames.find(frame=>frame.id===selectedId)||null;
 $: frame=following?liveFrame:frozen;
 $: state=frame?.views?.[seat]||frame?.views?.[0];
 $: player=state?.players?.[seat];
 $: map=maps.find(item=>item.id===(player?.mapId||frame?.map));
 $: board=state?.board?.length?state.board:map?.cells.map(cell=>({q:cell.q,r:cell.r,terrain:cell.terrain,restricted:cell.requiresBuildII,bonus:cell.placementBonusId||'',area:cell.continentArea||''}))||catalog?.board||[];
 $: cardMap=new Map(library?.cards.map(card=>[card.id,card])||[]);
 $: hand=player?.hand||[];
 $: played=player?.played||[];
 $: animals=played.filter(id=>cardMap.get(id)?.kind==='animal');
 $: sponsors=played.filter(id=>cardMap.get(id)?.kind==='sponsor');
 $: cardIds=cardTab==='hand'?hand:cardTab==='animal'?animals:cardTab==='sponsor'?sponsors:state?.display||[];
 $: logs=(state?.messages||[]).map((message,index)=>({message,index})).reverse();
 $: status=data?.status||{};
 $: summary=data?.summary||{};
 $: continuous=data?.continuous||{};
 $: direction=data?.direction||{};
 $: looping=['starting','running','stop_requested'].includes(continuous.phase);
 $: latestRound=summary.rounds?.[summary.rounds.length-1];
 $: audit=latestRound?.audit;
 $: evidence=summary.evidence;
 $: comparisonLabel=({direct:'候选对冠军',candidate_anchor:'候选对固定参照',control_anchor:'冠军对固定参照'} as Record<string,string>)[latestRound?.comparisonRole]||'候选对本轮对手';
 $: standards=audit?.thresholds||summary.nextStandards;
 $: curriculum=summary.curriculum;
 $: pacePreview=standards?.mapTurnTargets?standards:curriculum?.preview;
 $: paceTargets=pacePreview?.mapTurnTargets;
 $: completed=typeof status.roundGameBudget==='number'?(Number(status.completedBeforeBatch)||0)+(Number(status.batchCompleted)||0):latestRound?.games??pick(summary,'games','completed','completedGames','n')??pick(status,'completed','completedGames','gamesCompleted');
 $: total=status.roundGameBudget??latestRound?.games??pick(status,'games','total','totalGames','requestedGames');
 $: progress=typeof completed==='number'&&typeof total==='number'&&total>0?Math.min(100,completed/total*100):0;
 $: activeCount=pick(status,'active','activeGames','runningGames')??frames.filter(item=>!item.finished).length;
 $: stale=!!connectedAt&&now-connectedAt>5000;
 $: age=frame?.updatedAt?Math.max(0,Math.round((now-Date.parse(frame.updatedAt))/1000)):0;
 $: runState=String(pick(status,'state','phase','status')||'');
 $: runLabel=error?'连接中断':loading?'连接中':continuous.phase==='error'?'自动训练出错':continuous.phase==='stop_requested'?'本轮结束后停止':looping?'自动训练中':continuous.phase==='stopped'?'训练已停止':['completed','finished','complete','done'].includes(runState)?'训练完成':runState==='failed'?'训练出错':runState==='stopped'?'训练已停止':runState==='running'||runState.startsWith('round ')||Number(activeCount)>0?'训练进行中':'等待训练';
 $: results=data?.recentGames||[];
 $: winRate=audit?.pairedWinRate??pick(summary,'winRate','policyWinRate');
 const resultFrame=(result:Record<string,any>)=>frames.find(item=>item.seed===result.seed&&item.ruleset===result.ruleset&&item.policySeat===result.policySeat&&item.map===result.map);
 const resultScore=(result:Record<string,any>,own:boolean)=>{const index=own?result.policySeat??0:(result.policySeat??0)===0?1:0;return result[own?'policyScore':'opponentScore']??result.players?.find((p:any)=>p.seat===index)?.score??result.scores?.[index];};
 const resultOwnTurns=(result:Record<string,any>)=>result.players?.find((p:any)=>p.seat===(result.policySeat??0))?.ownTurns;

 function commandSummary(c:any){
  if(!c)return '未记录选择';
  const kinds:Record<string,string>={actionDraft:'轮抽行动卡',confirmTurn:'确认本回合',choice:'效果选择',undo:'毒液强制修订',harbor:'使用港口',useBonus:'领取奖励'};
  const words=[c.action?label(c.action):kinds[c.kind]||c.kind];
  if(c.mode==='x')words.push('取X标记');else if(c.mode==='money')words.push('拿钱并推进休息');
  if(c.boost)words.push('使用'+c.boost+'个X加强');
  if(c.cards?.length)words.push(c.cards.map((id:string)=>{const card:any=cardMap.get(id);return card?.nameZh||card?.name||'卡牌'+id;}).join('、'));
  if(c.buildings?.length)words.push(c.buildings.map((b:any)=>(b.cells?.length||0)+'格'+label(b.kind)).join('、'));
  if(c.tasks?.length)words.push(c.tasks.map((t:any)=>label(t.kind)+(t.target?' · '+label(t.target):'')).join('、'));
  if(c.choice)words.push(label(c.choice));
  if(c.kind==='confirmTurn')return words[0];
  return words.join(' · ');
 }
 function selectFrame(id:string){showAll=false;cursor=-1;detailFrame=null;selectedId=id;following=true;autoSelect=false;frozen=null;refresh();}
 function followNewGames(){autoRun=true;autoSelect=true;following=true;frozen=null;const next=frames.find(item=>!item.finished);if(next)selectedId=next.id;}
 function toggleFollow(){if(following){frozen=liveFrame?JSON.parse(JSON.stringify(liveFrame)):null;following=false;}else{following=true;frozen=null;}}
 onMount(()=>{
  initializeVisualStyle();
  let destroyed=false, busy=false, pending=false;
  const controller=new AbortController();
  async function get<T>(path:string):Promise<T>{const response=await fetch(path,{cache:'no-store',signal:controller.signal});if(!response.ok)throw new Error(`服务返回 ${response.status}`);return response.json();}
  async function poll(){
   if(destroyed)return;
   if(busy){pending=true;return;}
   busy=true;const targetRun=selectedRun, targetAuto=autoRun;
   try{
    const next=await get<TrainingData>('/api/training'+(!targetAuto&&targetRun?'?run='+encodeURIComponent(targetRun):''));
    if(destroyed||targetAuto!==autoRun||!targetAuto&&targetRun!==selectedRun)return;
    const changed=data?.observer?.run!==next.observer?.run;
    if(changed){selectedId='';detailFrame=null;cursor=-1;}
    data=next;error='';connectedAt=Date.now();
    if(next.observer){
     selectedRun=next.observer.run;
     const available=next.snapshots.filter(x=>x.available);
     if(!available.some(x=>x.id===selectedId)&&available.length)selectedId=available[0].id;
     const meta=next.snapshots.find(x=>x.id===selectedId), game=selectedId, position=cursor;
     const needed=!detailFrame||detailFrame.id!==game||position>=0&&position!==detailFrame.detail?.index||position<0&&(detailFrame.updatedAt!==meta?.updatedAt||detailFrame.detail?.index!==detailFrame.detail?.total-1);
     if(meta?.available&&needed){
      const result=await get<TrainingFrame>('/api/neural/frame?run='+encodeURIComponent(selectedRun)+'&game='+encodeURIComponent(game)+'&index='+position);
      if(result&&selectedId===game&&cursor===position)detailFrame=result;
     }
    }else{
     const selected=next.snapshots.find(x=>x.id===selectedId);
     if(!selectedId||following&&(!selected||autoSelect&&selected.finished))selectedId=(next.snapshots.find(x=>!x.finished)||selected||next.snapshots[0])?.id||'';
    }
   }catch(e){if(!destroyed)error=e instanceof Error?e.message:String(e);}
   finally{busy=false;if(!destroyed){loading=false;if(pending){pending=false;void poll();}}}
  }

  refresh=()=>{void poll();};
  void poll();
  void Promise.allSettled([get<ReferenceDeck>('/api/reference'),get<MapDefinition[]>('/api/maps'),get<Catalog>('/api/catalog')]).then(values=>{if(destroyed)return;const [cards,mapData,catalogData]=values;if(cards.status==='fulfilled')library=cards.value;else assetsError='卡牌资料暂时不可用';if(mapData.status==='fulfilled')maps=mapData.value;if(catalogData.status==='fulfilled')catalog=catalogData.value;});
  const interval=setInterval(()=>{now=Date.now();if(playing&&detailFrame?.detail){cursor=Math.min(detailFrame.detail.index+1,detailFrame.detail.total-1);if(cursor===detailFrame.detail.total-1)playing=false;}void poll();},1000);
  return()=>{destroyed=true;controller.abort();clearInterval(interval);};
 });
</script>

<svelte:head><title>{t($locale,'方舟动物园 · 机器人训练观测台','Ark Nova · Bot Training Observatory')}</title><meta name="description" content="实时查看本地机器人训练对局、真实动物园局面与实验结果。"/></svelte:head>

<div class="training-dashboard" data-cursor={cursor} data-run={selectedRun}>
 <header class="training-header">
  <div class="brand-mark" aria-hidden="true"><svg viewBox="0 0 36 36"><path d="M7 27V14l11-8 11 8v13M13 27V17h10v10M4 27h28M18 6V2" fill="none" stroke="currentColor" stroke-width="2"/><path d="M10 10 6 6M26 10l4-4" stroke="currentColor" stroke-width="2"/></svg></div>
  <div class="brand-text"><strong>{t($locale,'方舟动物园','Ark Nova')} <span>{t($locale,'/ 训练观测台','/ Training Observatory')}</span></strong><small>BOT TRAINING OBSERVATORY</small></div>
  <div class="header-spacer"></div>
  <LocaleSwitch/>
  <span class="read-only">{data?.selfplay?t($locale,'本机 AI 自战','Local Self-Play'):t($locale,'只读观测','Read-Only')}</span><span class="connection" class:offline={!!error||stale}><i></i>{data?.selfplay?({idle:t($locale,'等待开始','Idle'),running:t($locale,'正在自战','Running'),stopping:t($locale,'正在停止','Stopping'),stopped:t($locale,'已停止','Stopped'),completed:t($locale,'自然终局','Completed'),failed:t($locale,'出错停止','Failed')} as Record<string,string>)[data.selfplay.phase]:data?.observer?.state||runLabel}</span>
  <div class="last-sync"><small>{t($locale,'最后同步','Last Sync')}</small><span>{time(data?.updatedAt)||'—'}</span></div>
 </header>

 <main class="training-main">
  <div class="experiment-heading"><div><span class="eyebrow">LIVE EXPERIMENT</span><h1>{data?.experiment||'训练观战'}</h1></div><p>{data?.observer?data.observer.authority:looping?`自动连续训练 · 已完成 ${number(continuous.completedRounds)} 轮`:'真实对局 · 每秒同步局面'}</p></div>
  {#if data?.selfplay}
   <section class="selfplay-controls panel" aria-label="AI自战控制">
    <div><h2>一键 AI 自战并观战</h2><p>使用正式规则实时执行，各席位均为 {data.selfplay.bot.name}。自战不训练、不更新参数，记录独立保存。</p></div>
    <div class="selfplay-options">
     <label>人数<select bind:value={selfplayPlayers} disabled={selfplayBusy||['running','stopping'].includes(data.selfplay.phase)}><option value={2}>2人</option><option value={3}>3人</option><option value={4}>4人</option></select></label>
     <label>地图<select bind:value={selfplayMap} disabled={selfplayBusy||['running','stopping'].includes(data.selfplay.phase)}>{#each maps as m}<option value={m.id}>{m.id} · {m.nameZh}</option>{:else}<option value="0">地图0</option>{/each}</select></label>
     <label>牌池<select bind:value={selfplayRuleset} disabled={selfplayBusy||['running','stopping'].includes(data.selfplay.phase)}><option value="marine">海洋世界</option><option value="base">基础版</option></select></label>
     <label>行动卡<select bind:value={selfplayCards} disabled={selfplayRuleset==='base'||selfplayBusy||['running','stopping'].includes(data.selfplay.phase)}><option value="draft">海洋轮抽</option><option value="base">基础行动卡</option></select></label>
     <button class="selfplay-start" disabled={selfplayBusy||['running','stopping'].includes(data.selfplay.phase)} on:click={()=>controlSelfplay('start')}>{selfplayBusy?'处理中…':'开始 AI 自战'}</button>
     <button disabled={selfplayBusy||data.selfplay.phase!=='running'} on:click={()=>controlSelfplay('stop')}>停止自战</button>
     <a href="http://127.0.0.1:8787/play" target="_blank" rel="noreferrer">前往真人对战 ↗</a>
    </div>
    {#if data.selfplay.bot.warning}<p class="selfplay-warning">{data.selfplay.bot.warning}</p>{/if}
    {#if selfplayError||data.selfplay.error}<p class="selfplay-warning" role="alert">{selfplayError||data.selfplay.error}</p>{/if}
   </section>
  {/if}
  {#if continuous.phase==='error'}<div class="notice error" role="status">自动训练已停止：{continuous.message}</div>{/if}
  {#if continuous.phase==='review_required'}<div class="notice" role="status">本组假设已检验完，等待 AI 根据记录提出新假设；不会反复重试同一候选以碰运气晋级。</div>{/if}
  {#if evidence}<div class="notice"><b>固定假设验证 · {evidence.hypothesis?.name}</b> · 已完成 {evidence.completedRounds}/8 轮 · 参数冻结，整组结束后才判定
   {#if evidence.complete}<small>对冠军按地图平均得分率 {number(evidence.directMapBalancedScoreRate*100,1)}% · 同条件对参照的分差改善 {number(evidence.anchorMeanScoreMarginDelta,1)} · {evidence.accepted?'通过本组验证（未部署）':'未通过本组验证'}</small>{:else}<small>64局直接对战 + 候选/冠军各32局对同一参照；全部计入正常的16局轮次。</small>{/if}
  </div>{/if}
  {#if direction.name}<div class="notice"><b>当前调参方向 · {direction.name}</b>{#if direction.rationale} · {direction.rationale}{/if}<small>（新方向从下一轮计划生效）</small></div>{/if}
  {#if error}<div class="notice error" role="status">训练服务暂时不可用 · {error}。正在自动重连{data?'，保留最后一次真实局面':''}。</div>{:else if stale}<div class="notice" role="status">数据同步延迟，正在等待训练服务。</div>{/if}
  {#if data?.selfplay}
   <section class="selfplay-metrics"><div class="metric"><span>本局子决策</span><strong>{number(data.selfplay.steps??0)}</strong><p>正式行动与效果选择分别执行</p></div><div class="metric"><span>对局状态</span><strong>{data.selfplay.phase==='completed'?'已完局':data.selfplay.phase==='running'?'进行中':data.selfplay.phase==='failed'?'失败':'等待 / 已停止'}</strong><p>停止或错误不算平局</p></div><div class="metric"><span>模型学习更新</span><strong>0</strong><p>此入口只对局与观战</p></div></section>
  {:else if data?.observer}
   <section class="neural-controls panel">
    <label>运行记录 <select bind:value={selectedRun} on:change={e=>{selectedRun=e.currentTarget.value;autoRun=false;selectedId='';detailFrame=null;cursor=-1;autoSelect=false;refresh();}}>{#each data.observer.runs as r}<option value={r.id}>{r.test?'历史记录播放测试 · ':''}{r.id} · {r.authority}</option>{/each}</select></label>
    <button on:click={()=>{autoRun=true;autoSelect=true;}}>跟随最新运行</button><p>{data.observer.active?'实时读取中':'暂无活动训练，可浏览最近和历史记录'} · {data.observer.authority}</p>
    {#if data.observer.specialTest}<strong>历史记录播放测试／专项材料，非自然训练对局，不产生学习样本。</strong>{/if}
    <div class="neural-metrics">
     <div><small>自然完局 / 计划</small><b>{data.observer.natural} / {data.observer.planned}</b></div>
     <div><small>已提交训练局 / 批次</small><b>{data.observer.committedGames} / {data.observer.committedBatches}</b></div>
     <div><small>同时运行</small><b>{status.active??0} 局</b></div><div><small>已提交样本 / 实际更新</small><b>{number(data.observer.samples)} / {data.observer.optimizerCalls}</b></div>
     <div><small>最近有效模型</small><b>{data.observer.checkpoint}</b></div>
    </div>
    <p>对手：{data.observer.frozen} · {data.observer.device} · CPU/GPU利用率：未记录</p>
    {#if data.observer.group}
      <div class="neural-quality">
        <h2>训练质量 · {data.observer.group}组 · {data.observer.checkpoint}</h2>
        <p>价值损失：{data.observer.lossVersion}。取X仅作观察，不惩罚、不禁止；存在其他候选不代表它更优。</p>
        {#each data.observer.qualityBatches || [] as q}
          <p>第{q.batch}批（{q.committed?'已提交学习':'未提交学习'}）：真实主行动 {q.rootChoices} 次，取X {q.chosenX} 次（{number(q.rootChoices?q.chosenX/q.rootChoices*100:0,1)}%）；取X总联合概率平均 {number(q.meanXProbability*100,1)}%。</p>
          <p>仅取X可用 {q.onlyXRoots} 次；有其他主行动可用 {q.otherActionRoots} 次，其中选择取X {q.chosenXWithOther} 次（有动物方案 {q.chosenXWithAnimal} 次、有协会方案 {q.chosenXWithAssociation} 次）。</p>
          {#each Object.entries(q.byOpponent || {}) as [opponent, stats]}
            <p>对{opponent}：本方样本 {(stats as any).samples}；预测&lt;−0.95却实际获胜 {(stats as any).wrongPessimisticWinSamples} 个；采样价值范围 {number((stats as any).valueMin,4)} 至 {number((stats as any).valueMax,4)}。</p>
          {/each}
        {/each}
        {#if data.observer.comparison}
          <h3>冻结评测对照 · {data.observer.comparison.status==='completed'?'已完成':'未完成，不能比较优劣'}</h3>
          {#if data.observer.comparison.models}
            <table><thead><tr><th>实验模型</th><th>固定对手</th><th>局数</th><th>胜 / 平 / 负</th><th>平均分差</th></tr></thead><tbody>
              {#each data.observer.comparison.models as model}{#each model.opponents as opponent}<tr><td>{model.model}</td><td>{opponent.opponent==='F'?'冻结E1':'启发式H'}</td><td>{opponent.games}</td><td>{opponent.wins} / {opponent.draws} / {opponent.losses}</td><td>{number(opponent.meanScoreDifference,1)}</td></tr>{/each}{/each}
            </tbody></table>
          {/if}
          <p>{data.observer.comparison.note || data.observer.comparison.error}；原交付E1保持不变。</p>
        {/if}
      </div>
    {/if}
    {#if data.observer.error}<div class="notice error">运行已停止：{data.observer.error}。未提交整批的数据不参与学习。</div>{/if}
    <details><summary>来源与模型说明</summary><p>{data.observer.offline}。已完局不等于已用于训练。评测不更新参数；H为启发式，F为冻结模型，不能统一称为自我对弈。</p></details>
    {#if data.observer.events?.length}
      <details class="neural-events"><summary>本次运行阶段记录（真实时间）</summary>
        {#each data.observer.events as event}
          <p>{event.time} · {({ sampling: '开始对局', learning: '开始更新参数', committed: '提交新模型', failed: '错误停止' } as Record<string, string>)[event.stage] || event.stage}{event.samples != null ? ` · ${event.samples} 条本方样本` : ''}{event.updates != null ? ` · 计划 ${event.updates} 次更新` : ''}{event.checkpoint ? ` · ${event.checkpoint}` : ''}</p>
        {/each}
      </details>
    {/if}
   </section>
  {:else}
  <section class="metric-grid" aria-label="批次训练统计">
   <div class="metric"><span>整轮进度 · 配对对弈</span><strong>{number(completed)}<small> / {number(total)} 局</small></strong><div class="progress"><i style={`width:${progress}%`}></i></div></div>
   <div class="metric"><span>正在对弈</span><strong>{number(activeCount)}<small> 局</small></strong><p>局面每秒自动刷新</p></div>
   <div class="metric"><span>本批对战得分率（平局计半）</span><strong>{typeof winRate==='number'?number(winRate<=1?winRate*100:winRate,1)+'%':'—'}</strong><p>{audit?`${comparisonLabel} · ${number(latestRound.games)} 局，不代表整体提升`:'等待整轮结果'}</p></div>
   <div class="metric"><span>策略平均自身回合</span><strong>{number(audit?.meanCandidateOwnTurns,1)}</strong><p>{audit?'最近整轮 · 游戏结束时计数':'等待整轮结果'}</p></div>
   <div class="metric"><span>执行状态</span><strong class="state-value">{runLabel}</strong><p>失败 {number(audit?.duel?.failures??pick(summary,'errors','failed')??pick(status,'failed','errors'))} 局 · 晋升 {number(summary.promotions)} 次</p></div>
  </section>
  <div class="audit-band"><span><b>{standards?.mapTurnTargets?'按地图目标达标比例':`${audit?.attainment?.turnTarget??standards?.turnTarget??50} 回合内对局结束比例`}</b> {audit?number(audit.attainment.rate*100,1)+'% · '+audit.attainment.reached+'/'+audit.attainment.games+' 局':'等待整轮结果'}</span><span>受测方触发终局 {audit?number(audit.candidateTriggeredGames)+'/'+number(audit.attainment.games)+' 局':'—'} · 速度比例目标 ≥ {number((standards?.attainmentMin??.7)*100)}%</span><small>结束回合数包含对手先结束；地图目标的比例先按各地图计算再平均。本批结果不能单独证明变强。</small></div>
  {#if curriculum}
   <div class="notice"><b>渐进目标 · {curriculum.active?'已启用':'下一验证组启用，本组标准保持不变'}</b>
    <small>基准回合 {curriculum.config.baseTurnTarget.join(' → ')}；按地图小幅调整。连续两个完整验证组通过后才进入下一阶段，得分与合法性验证保持不变。</small>
    <details><summary>查看各地图的{curriculum.active?'阶段':'起步'}目标（基准 {pacePreview.turnTarget} 回合，达标比例 ≥ {number(pacePreview.attainmentMin*100)}%）</summary>
     <div class="map-targets">{#each Object.entries(paceTargets||{}) as [id,target]}<span><b>{maps.find(m=>m.id===id)?.nameZh||'地图 '+id}</b> {number(target)} 回合</span>{/each}</div>
     <small>地图差异来自固定参考策略的少量历史对局，仅作保守校准；不是地图难度的定论。目标在验证组开始前冻结。</small>
    </details>
   </div>
  {/if}

  {/if}
  <div class="observer-grid">
   <aside class="match-list panel">
    <div class="panel-title"><h2>{data?.selfplay?"自战对局":"训练对局"}</h2><span>{frames.length} 个快照</span></div>
    <div class="match-scroll">
     {#each frames as item (item.id)}
      <button disabled={!!data?.observer&&!item.available} class="match-item" class:selected={selectedId===item.id} on:click={()=>selectFrame(item.id)} aria-pressed={selectedId===item.id}>
       <div><b>对局 {short(item.id)}</b><i class:done={item.finished} class:failed={!!item.error}></i></div>
       <span>{item.stateLabel||(item.error?'执行出错':data?.selfplay?.phase==='stopped'?'已停止（未完局）':item.finished?'已结束':'正在对弈')} <em>第 {number(item.turn??item.views?.[0]?.turn)} 回合</em></span>
       <small>{item.ruleset==='marine'?'海洋世界':'基础版'} · 地图 {item.map} · 种子 {item.seed}</small>{#if data?.observer}<small>{item.model} 对 {item.opponent} · {item.evaluation?'独立评测':item.usedForTraining?'已用于训练':'未用于训练'}{!item.available?' · 尚无记录':''}</small><small>席位{item.actor??'—'} · {item.phase||'等待状态'}{#each item.tracks||[] as t} · 吸引{t.appeal}/保护{t.conservation}{/each}</small>{/if}
      </button>
     {:else}<div class="empty-list">{loading?'正在连接训练服务…':'等待第一局训练开始'}<small>对局生成后会自动显示在这里</small></div>{/each}
    </div>
    <div class="list-footer"><i></i>局面来自真实游戏引擎</div>
   </aside>

   <section class="game-panel panel">
    {#if frame?.detail}
     <div class="neural-replay" data-game={frame.id}>
      <b>{frame.detail.terminal?'正式终局':frame.detail.error?'错误停止':'记录局面'} · 第{frame.views[0]?.turn}回合 · 席位{frame.detail.actor} · {frame.detail.phase}</b>
      <p>{frame.detail.index+1} / {frame.detail.total} 个记录窗口 · 记录视角：席位{frame.detail.viewSeat}（其他席位隐藏手牌不显示）</p>
      <div><button on:click={()=>{cursor=0;following=true;refresh();}}>最早</button><button on:click={()=>{cursor=Math.max(0,frame!.detail.index-1);following=true;refresh();}}>上一步</button><button on:click={()=>{cursor=Math.min(frame!.detail.total-1,frame!.detail.index+1);following=true;refresh();}}>下一步</button><button on:click={()=>{cursor=-1;following=true;refresh();}}>最新</button><button on:click={()=>{playing=!playing;cursor=frame!.detail.index;following=true;}}>{playing?'暂停播放':'播放记录'}</button></div>
      <input aria-label="历史位置" type="range" min="0" max={frame.detail.total-1} value={frame.detail.index} on:input={e=>{cursor=Number(e.currentTarget.value);following=true;refresh();}}/>
      {#if frame.detail.undone}<div class="notice">此选择真实发生过，但其游戏效果已被后续毒液强制修订撤销。</div>{/if}
      {#if frame.detail.revision}<div class="notice">毒液强制修订：原分支撤销到事件{frame.detail.undoTo}。这里只浏览历史，不向训练发送撤回。</div>{/if}
      {#if frame.detail.command}<p><b>记录中的选择：{commandSummary(frame.detail.command)}</b></p><details><summary>查看原始命令（{frame.detail.applied===true?'上一操作已执行':frame.detail.eventType==='rejected-decision'?'编码失败，当前选择未执行':'执行状态以原记录为准'}）</summary><pre>{JSON.stringify(frame.detail.command,null,2)}</pre></details>{/if}
      {#if frame.detail.choice?.probabilities?.length}
       <p><b>{frame.detail.choice.model} · {label(frame.detail.choice.hierarchy?.family||'效果选择')}</b> → 类别概率 {number((frame.detail.choice.hierarchy?.familyProbability||0)*100,2)}% → 类内概率 {number((frame.detail.choice.hierarchy?.conditionalProbability||0)*100,2)}% → 联合概率 {number((frame.detail.choice.hierarchy?.jointProbability||0)*100,2)}%。概率不是胜率。</p>
       <details on:toggle={e=>showAll=e.currentTarget.open}><summary>查看全部 {frame.detail.choice.candidates.length} 个原始候选及概率</summary>{#if showAll}{#each frame.detail.choice.candidates as c,i}<pre>{number(frame.detail.choice.probabilities[i]*100,3)}% · {commandSummary(c)} · {JSON.stringify(c)}</pre>{/each}{/if}</details>
      {:else}<p>此窗口未记录神经网络概率；不推测概率或选择理由。</p>{/if}
      {#if frame.detail.error}<div class="notice error">{frame.detail.error} · {frame.detail.eventType==='rejected-decision'?'当前选择在编码阶段停止，未执行':frame.detail.applied===true?'上一操作已执行；错误发生于后续窗口':'当前操作执行状态见原记录'}；上一步{frame.detail.previousApplied===true?'已执行':'执行状态见记录'} · 本批是否学习以左侧提交标记为准，最近有效模型 {data?.observer?.checkpoint}</div>{/if}
      <small>前后跳转、暂停播放均只改变观看位置，不影响训练。</small>
     </div>
    {/if}

    <div class="panel-title match-title"><div><h2>{frame?'对局 '+short(frame.id):'实时动物园'}</h2><span>{frame?`种子 ${frame.seed} · ${frame.ruleset==='marine'?'海洋世界':'基础版'}`:'选择对局查看局面'}</span></div><div class="match-controls"><button class="follow-button" on:click={followNewGames} aria-pressed={autoSelect}>跟随新对局</button><button class="follow-button" class:paused={!following} on:click={toggleFollow} disabled={!frame} aria-pressed={!following}>{following?'Ⅱ 暂停跟随':'▶ 恢复跟随'}</button></div></div>
    {#if state&&player&&frame}
     <div class="seat-grid" aria-label="切换机器人视角">
      {#each state.players as bot,i}
       <button class="seat-card" class:active={seat===i} class:opponent={i!==frame.policySeat} on:click={()=>seat=i} aria-pressed={seat===i}>
        <div class="seat-name"><span class="seat-dot"></span><b>{bot.name||`机器人 ${i+1}`}</b><small>{data?.selfplay?data.selfplay.bot.name:i===frame.policySeat?(frame.model||'学习模型'):frame.opponent==='H'?'启发式H':frame.opponent==='F'?'冻结模型 '+(frame.frozenOpponent||''):'记录中的对手'}</small>{#if state.active===i&&!frame.finished}<span class="turn-indicator">行动中</span>{/if}</div>
        <div class="seat-numbers"><strong title={state.phase==='ended'?'最终分数':'实时轨道分数，终局奖励尚未结算'}>{number(score(bot,state.phase))}<small>分</small></strong><span>魅力 <b>{number(bot.appeal)}</b></span><span>保护 <b>{number(bot.conservation)}</b></span><span>钱币 <b>{number(bot.money)}</b></span></div>
       </button>
      {/each}
     </div>
     <div class="zoo-heading"><div><h3>{player.name}的动物园</h3><span>{map?.nameZh||'地图 '+(player.mapId||frame.map)}</span></div><span class="phase-label">{data?.selfplay?.phase==='stopped'?'已停止（未完局）':frame.finished?'已结束':phases[state.phase]||state.phase} · 自身 {number(ownTurns(player))} 回合 · {frame.step} 步</span></div>
     <div class="zoo-landscape">
      <div class="zoo-summary"><span class="eyebrow">ZOO STATUS</span><div><GameIcon kind="reputation" size={24}/><span>声望</span><strong>{number(player.reputation)}</strong></div><div><GameIcon kind="worker" size={24}/><span>可用事务员</span><strong>{number(player.available)}<small>/{number(player.workers)}</small></strong></div><div><GameIcon kind="income" size={24}/><span>固定收入</span><strong>{number(player.income)}</strong></div><div><GameIcon kind="x" size={24}/><span>X 标记</span><strong>{number(player.x)}</strong></div><p>{player.enclosures?.length||0} 栋建筑<br/>{animals.length} 张动物 · {sponsors.length} 张赞助商</p></div>
      <div class="real-zoo">{#if board.length}<LiveZoo definition={map} mapId={player.mapId||frame.map} ownerKey={seat} {board} enclosures={player.enclosures||[]}/>{:else}<div class="map-unavailable">地图资料正在加载</div>{/if}</div>
     </div>
     <div class="action-row" aria-label="真实行动卡槽位">
      {#each player.actions||[] as action,i}<div class="action-slot" class:upgraded={action.upgraded}><b class="power">{player.actionStrengths?.[i]??i+1}</b><GameIcon kind={action.kind} size={24}/><strong>{label(action.kind)}</strong><span>{action.upgraded?'II':'I'}{action.variant?' · '+action.variant:''}</span>{#if action.constricted||action.venom}<small>{action.constricted?'缠绕 ':''}{action.venom?'毒液':''}</small>{/if}</div>{/each}
     </div>
     <div class="zoo-footer"><span>合作动物园 {player.partners?.map(label).join(' / ')||'—'}</span><span>大学 {player.universities?.map(label).join(' / ')||'—'}</span><small>{following?`${age} 秒前更新`:'已暂停画面跟随'}</small></div>
     {#if frame.error}<div class="notice error">本局执行错误：{frame.error}</div>{/if}
    {:else}<div class="game-empty"><div class="empty-zoo-icon"><GameIcon kind="enclosure" size={66}/></div><h3>{loading?'正在连接训练观测台':'等待真实对局局面'}</h3><p>训练开始后，地图、动物、手牌与行动会在这里实时更新。</p></div>{/if}
   </section>

   <aside class="journal-panel panel"><div class="panel-title"><h2>行动记录</h2><span>{logs.length} 条</span></div><div class="journal-meta"><span>{state?`第 ${state.round} 轮`:'等待对局'}</span><span>休息 {number(state?.break)} / {number(state?.breakLimit)}</span></div><div class="log-scroll">{#each logs.slice(0,120) as entry}<div class="log-entry"><span>{String(entry.index+1).padStart(3,'0')}</span><p>{entry.message}</p></div>{:else}<div class="empty-list">还没有行动记录<small>按最新行动优先显示</small></div>{/each}</div><div class="list-footer">牌库 {number(state?.deckCount)} · 弃牌 {number(state?.discardCount)}</div></aside>
  </div>

  <section class="cards-panel panel"><div class="panel-title cards-title"><div class="card-tabs" role="tablist" aria-label="卡牌区域">{#each [{id:'hand',name:'手牌',count:hand.length},{id:'animal',name:'已打出动物',count:animals.length},{id:'sponsor',name:'已打出赞助商',count:sponsors.length},{id:'market',name:'公共展示区',count:state?.display?.length||0}] as tab}<button role="tab" aria-selected={cardTab===tab.id} class:active={cardTab===tab.id} on:click={()=>cardTab=tab.id as typeof cardTab}>{tab.name}<span>{tab.count}</span></button>{/each}</div><div class='card-toolbar'><small>{player?player.name+'视角 · 悬停或点击查看卡牌':'选择一个训练对局'}</small><VisualStyleSwitch/></div></div><div class="training-card-row" role="tabpanel" aria-label={cardTab==='hand'?'当前机器人手牌':'真实卡牌'}>{#each cardIds as id,i (`${i}:${id}`)}{@const card=cardMap.get(id)}{#if card}<TableCard card={{...card,liveValues:state?.cardValues?.[id]}} slot={cardTab==='market'?i+1:0} onselect={()=>detail=card}/>{:else}<div class="unknown-card"><small>卡牌 {id}</small><p>{assetsError||'正在加载卡牌资料'}</p></div>{/if}{:else}<div class="cards-empty">{!state?'真实局面加载后显示卡牌':cardTab==='hand'?(data?.observer&&seat!==frame?.detail?.viewSeat?'该席位私有手牌未在此记录视角公开':'当前机器人没有手牌'):cardTab==='market'?'当前展示区为空':'尚未打出此类卡牌'}</div>{/each}</div></section>

  <section class="results-panel panel"><div class="panel-title"><h2>最近完成的对局</h2><span>真实对局结果与失败记录</span></div><div class="results-scroll"><table><thead><tr><th>对局 / 种子</th><th>规则 / 地图</th><th>结果</th><th>策略得分</th><th>对手得分</th><th>策略自身回合</th><th>完成时间</th><th></th></tr></thead><tbody>{#each results as result,i}{@const matchedFrame=resultFrame(result)}{@const resultId=String(result.id??result.gameId??matchedFrame?.id??'')}{@const policyScore=resultScore(result,true)}{@const opponentScore=resultScore(result,false)}<tr><td><b>{resultId?short(resultId):'第 '+(i+1)+' 局'}</b><small>种子 {result.seed??'—'}</small>{#if data?.observer}<small>{result.model} 对 {result.opponent} · {result.usedForTraining?'已用于训练':'未用于训练'}</small>{/if}</td><td>{result.ruleset==='marine'?'海洋世界':'基础版'}<small>地图 {result.map??result.mapId??'—'}</small></td><td><span class="result-badge" class:win={!result.error&&(result.result==='win'||typeof policyScore==='number'&&typeof opponentScore==='number'&&policyScore>opponentScore)}>{result.result==='interrupted'?'中断，非平局':result.error?'失败':result.result==='win'?'胜':result.result==='loss'?'负':result.result==='draw'?'平':typeof policyScore==='number'&&typeof opponentScore==='number'?policyScore>opponentScore?'胜':policyScore<opponentScore?'负':'平':'已结束'}</span></td><td>{number(policyScore,1)}</td><td>{number(opponentScore,1)}</td><td>{number(resultOwnTurns(result))}</td><td>{time(result.finishedAt??result.updatedAt??result.completedAt)}</td><td>{#if frames.some(item=>item.id===resultId)}<button class="inspect-result" on:click={()=>selectFrame(resultId)}>查看局面 ↗</button>{/if}</td></tr>{:else}<tr><td colspan="8" class="no-results">尚无完成对局，等待第一局结束。</td></tr>{/each}</tbody></table></div></section>
  <footer class="training-footer"><span>ARK NOVA / BOT LAB</span><span>局面与统计均读取本地训练记录</span><span>{time(data?.updatedAt)}</span></footer>
 </main>
</div>
<CardHover/>
{#if detail}<CardRules card={detail} onclose={()=>detail=null}/>{/if}
