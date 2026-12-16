<script lang="ts">
 import {onMount} from 'svelte';
 import type {Envelope,RoomSeat} from './types';
 import GameIcon from './GameIcon.svelte';
 import MatchMapPicker from './MatchMapPicker.svelte';
 import {
  COMPUTE_MODE_OPTIONS,
  STANDARD_BUDGET_OPTIONS,
  gen4BudgetOptions,
  isGen4TitanEligible,
  normalizeBudgetForMode,
  roomOptionsKey as settingsKey,
} from './room-options';
 import type {MapDefinition,GameOptions} from './map-types';
 export let catalog:MapDefinition[]=[];
 export let room:Envelope|null=null;export let token='';export let onroom:(d:any)=>void=()=>{};export let onnewroom:()=>void=()=>{};
 let features:{hostKick?:boolean;timeoutAI?:boolean}={};let timeoutSeconds=0;
 type SaveItem={code:string;started:boolean;capacity:number;names:string[];engine:string;botPolicy:string;botBudget:string;botSeats?:number[];events:number;phase:string;turn:number;updatedAt:number;sizeBytes:number};
 let saves:SaveItem[]=[];let savesLoading=false;
 async function loadSaves(){savesLoading=true;try{const r=await fetch('/api/saves');if(r.ok){const d=await r.json();saves=d.saves||[]}}catch{}finally{savesLoading=false}}
 onMount(()=>{void fetch('/api/health').then(r=>r.json()).then(h=>features=h.features||{}).catch(()=>{});void loadSaves()});
 let name='园长',code='',seed='',error='',notice='',origin='',synced='',botBudget='deep',botCompute='gpu';
 let busy=false,copied=false,showMaps=false,asSpectator=false;let mode:'online'|'local'='online';let capacity=2;let seats:RoomSeat[]=[];
 let options:GameOptions={playMode:'early-access',rulesProfile:'bga',ruleset:'base',peaceful:false,actionCards:'draft',mapMode:'chosen',maps:['0','0'],mapPool:['0','A'],allowDuplicateMaps:true};
 onMount(()=>{origin=location.origin;const invite=new URLSearchParams(location.search).get('room')?.toUpperCase()||'';if(/^[A-F0-9]{8}$/.test(invite))code=invite});
 $: gen4Eligible=isGen4TitanEligible(capacity,options,room?.state);
 $: budgetOptions=gen4Eligible?gen4BudgetOptions(botCompute):STANDARD_BUDGET_OPTIONS;
 $: {const nb=normalizeBudgetForMode(botBudget,gen4Eligible);if(nb!==botBudget)botBudget=nb;}
 $: revisionKey=room?`${room.code}:${room.configRevision??0}`:'';
 $: if(room&&revisionKey!==synced){synced=revisionKey;capacity=room.capacity;timeoutSeconds=room.timeoutSeconds||0;const roomOptions=room.options?{...options,...room.options,promoPacks:[...(room.options.promoPacks||[])],maps:[...(room.options.maps||[])],mapPool:[...(room.options.mapPool||[])]}:options;if(room.options)options=roomOptions;const elig=isGen4TitanEligible(room.capacity,roomOptions,room.state);botBudget=normalizeBudgetForMode(room.botBudget||'deep',elig);botCompute=room.botCompute==='cpu'?'cpu':'gpu'}
 $: host=room?(room.isHost??room.you===0):true;
 $: spectator=!!room&&room.you<0;
 $: locked=!!room?.started;
 $: seats=room?.seats??Array.from({length:room?.capacity??capacity},(_,index)=>({index,name:room?.names[index]||'',kind:room?.names[index]?(room.botSeats?.includes(index)?'bot':'human'):'empty',isYou:room?.you===index}));
 $: occupied=seats.filter(s=>s.kind!=='empty').length;
 $: validPool=options.mapMode==='chosen'||options.mapPool.length>=(options.allowDuplicateMaps?1:capacity);
 $: dirty=!!room&&!!room.options&&(capacity!==room.capacity||timeoutSeconds!==(room.timeoutSeconds||0)||botBudget!==normalizeBudgetForMode(room.botBudget||'deep',gen4Eligible)||botCompute!==(room.botCompute||'gpu')||settingsKey(gameOptions(options,capacity))!==settingsKey(room.options));
 $: inviteUrl=room&&origin?`${origin}/play?room=${encodeURIComponent(room.code)}`:'';
 function resize(n:number){capacity=n;options={...options,maps:Array.from({length:n},(_,i)=>options.maps[i]||'0')}}
 function gameOptions(selectedOptions=options,count=capacity){return {...selectedOptions,maps:selectedOptions.maps.slice(0,count),promoPacks:selectedOptions.promoPacks?.length?selectedOptions.promoPacks:undefined,actionCards:selectedOptions.ruleset==='marine'?selectedOptions.actionCards:'base'}}
 function togglePromo(pack:string){const packs=options.promoPacks||[];options={...options,promoPacks:packs.includes(pack)?packs.filter(id=>id!==pack):[...packs,pack]}}
 async function api(path:string,body?:unknown,method='POST'){const r=await fetch(path,{method,headers:{'Content-Type':'application/json',...(token?{Authorization:`Bearer ${token}`}:{})},...(body===undefined?{}:{body:JSON.stringify(body)})});const d=await r.json();if(!r.ok)throw Error(d.error||'连接失败');return d}
 async function run(action:()=>Promise<void>){busy=true;error='';notice='';try{await action()}catch(e){error=e instanceof Error?e.message:String(e)}finally{busy=false}}
 function receive(next:Envelope){room=next;onroom({token,room:next})}
 function create(){return run(async()=>{const d=await api('/api/rooms',{name,capacity,timeoutSeconds,botBudget,botCompute,local:mode==='local',role:mode==='online'&&asSpectator?'spectator':'player',...(seed?{seed:Number(seed)}:{}),options:gameOptions()});token=d.token;room=d.room;onroom(d);void loadSaves()})}
 function join(role:'player'|'spectator'){return run(async()=>{const d=await api(`/api/rooms/${code.trim().toUpperCase()}/join`,{name,role});token=d.token;room=d.room;onroom(d);void loadSaves()})}
 function sit(seat:number|null){return run(async()=>{if(room)receive(await api(`/api/rooms/${room.code}/seat`,{expected:room.configRevision,seat}))})}
 function bot(seat:number,action:'add'|'remove'){return run(async()=>{if(room)receive(await api(`/api/rooms/${room.code}/bots`,{expected:room.configRevision,seat,action}))})}
 function kick(seat:number,playerName:string){if(!confirm(`将 ${playerName} 移出准备中的房间？`))return;return run(async()=>{if(room)receive(await api(`/api/rooms/${room.code}/kick`,{expected:room.configRevision,seat}))})}
 function persist(){return run(async()=>{if(room){receive(await api(`/api/rooms/${room.code}/options`,{expected:room.configRevision,capacity,timeoutSeconds,botBudget,botCompute,options:gameOptions()}));notice='房间设置已保存'}})}
 function removeSave(targetCode:string){if(!confirm(`确认删除房间 ${targetCode} 的服务器存档？删除后无法恢复。`))return;return run(async()=>{await api(`/api/saves/${targetCode}`,undefined,'DELETE');try{const h=JSON.parse(localStorage.getItem('arknova-room-history')||'[]');localStorage.setItem('arknova-room-history',JSON.stringify(h.filter((x:any)=>x.code!==targetCode)))}catch{}await loadSaves();if(room?.code===targetCode)onnewroom();notice=`已删除存档 ${targetCode}`})}
 function wipeSaves(){if(!confirm(`确认清空全部 ${saves.length} 个服务器存档？此操作不可撤销。`))return;return run(async()=>{await api('/api/saves',undefined,'DELETE');localStorage.removeItem('arknova-room-history');await loadSaves();if(room)onnewroom();notice='已清空全部服务器存档'})}
 function openSave(targetCode:string){const url=new URL('/play',location.origin);url.searchParams.set('room',targetCode);location.href=url.toString()}
 function ownMap(map:string){return run(async()=>{if(room)receive(await api(`/api/rooms/${room.code}/map`,{expected:room.configRevision,map}))})}
 function start(){return run(async()=>{if(room)receive(await api(`/api/rooms/${room.code}/start`,{}))})}
 async function copyInvite(){try{await navigator.clipboard.writeText(inviteUrl);copied=true}catch{error='请选中邀请链接后手动复制。'}}
 function mapName(id:string){return catalog.find(m=>m.id===id)?.nameZh||`地图 ${id||'0'}`}
</script>

<section class="room-lobby" aria-label="桌游房间大厅">
 <header class="lobby-heading"><div><small>ARK NOVA · PRIVATE ROOM</small><h1>{room?'方舟动物园 · 私人房间':'准备一桌方舟动物园'}</h1><p>{room?'选好座位和地图，等朋友到齐后开局。':'邀请朋友，或安排机器人一起经营动物园。'}</p></div><div class="heading-tags"><span>{options.ruleset==='marine'?'海洋世界':'基础版'}</span><span>{room?.capacity??capacity} 人桌</span>{#if room}<span class="role-tag">{host?'房主 · ':''}{spectator?'观战':'已入座'}</span>{/if}</div></header>
 <div class="lobby-grid">
  <aside class="room-social">
   {#if room}
    <section class="room-card offline-card"><small>本地单机房间</small><strong class="room-code">{room.code}</strong><p>远程联机模块已从公开版本移除，仅支持本机访问（127.0.0.1）。</p></section>
    <section class="room-card spectators"><h2>观众 <span>{room.spectators?.length??0}</span></h2>{#if room.spectators?.length}{#each room.spectators as person}<div class="spectator-person"><span class="small-avatar">{person.name.slice(0,1)}</span><span>{person.name}</span>{#if person.isYou}<small>你</small>{/if}</div>{/each}{:else}<p>暂时还没有观众</p>{/if}{#if !locked&&!spectator}<button on:click={()=>sit(null)} disabled={busy}>站起，改为观战</button>{/if}</section>
    {#if host}<p class="host-note">你是房主。即使观战，也能管理座位和开始对局。</p>{/if}
    <section class="room-card another-room"><button disabled={busy} on:click={onnewroom}>新建 / 加入另一房间</button><p>当前房间与席位保留。用原邀请链接可返回。</p></section>
   {:else}
    <section class="room-card identity-card"><h2>你的席位</h2><label>称呼<input maxlength="24" bind:value={name} placeholder="朋友怎么称呼你"/></label><div class="segments"><button aria-pressed={mode==='online'} on:click={()=>mode='online'}>联机房间</button><button aria-pressed={mode==='local'} on:click={()=>mode='local'}>本机多席</button></div>{#if mode==='online'}<label class="check"><input type="checkbox" bind:checked={asSpectator}/>建房后先观战</label>{:else}<p>同一浏览器切换席位，适合本机试玩。</p>{/if}</section>
    
   {/if}
   
  </aside>

  <main class="table-room"><div class="table-heading"><div><small>{room?'房间大厅':'新房间预览'}</small><h2>{locked?'对局已开始':room?'等待入座':'选一张桌子，坐下来'}</h2></div><span class="table-status">{room?`${occupied} / ${room.capacity} 席已就位`:'2–4 人 · 自由安排座位'}</span></div>
   <div class="table-stage" class:four-seats={seats.length>2} class:three-seats={seats.length===3}>
    <div class="table-felt"><GameIcon kind={options.ruleset==='marine'?'sea_animal':'animals'} size={74}/><strong>ARK NOVA</strong><span>方 舟 动 物 园</span><small>{options.ruleset==='marine'?'海洋世界':'基础版'} · {options.peaceful?'和平模式':'标准互动'}</small></div>
    <div class="seat-grid" class:many={seats.length>2}>
     {#each seats as seat (seat.index)}
      <article class="seat-card" class:empty={seat.kind==='empty'&&!!room} class:you={seat.isYou} class:third={seats.length===3&&seat.index===2}>
       <div class="seat-top"><span>座位 {seat.index+1}</span><small>{seat.kind==='bot'?'机器人':seat.isYou?'你的座位':seat.kind==='human'?'已入座':'空席'}</small></div>
       <div class="seat-avatar" class:bot-avatar={seat.kind==='bot'}>{seat.kind==='bot'?'◆':seat.name?seat.name.slice(0,1):!room&&seat.index===0&&!asSpectator?name.slice(0,1):'＋'}</div>
       <h3>{seat.name||(!room&&seat.index===0&&!asSpectator?name:'等待园长入座')}</h3><p>{seat.kind==='bot'?'自动行动 · 可在开局前移除':seat.isYou?'准备好你的动物园了吗？':seat.kind==='human'?'一起经营，一起保护':'邀请朋友，也可安排机器人'}</p>
       <div class="seat-actions">{#if room&&!locked}{#if seat.kind==='empty'}<button class="primary" disabled={busy} on:click={()=>sit(seat.index)}>坐下</button>{#if host}<button disabled={busy} on:click={()=>bot(seat.index,'add')}>安排机器人</button>{/if}{:else if seat.kind==='bot'&&host}<button disabled={busy} on:click={()=>bot(seat.index,'remove')}>移除机器人</button>{:else if seat.isYou}<button disabled={busy} on:click={()=>sit(null)}>站起观战</button>{:else if host&&features.hostKick}<button disabled={busy} on:click={()=>kick(seat.index,seat.name)}>移出房间</button>{:else}<span>等待房主开局</span>{/if}{:else if locked}<span>正在对局</span>{:else}<span>{seat.index===0&&!asSpectator?'建房后为你保留':'建房后安排席位'}</span>{/if}</div>
       <div class="seat-map">{options.mapMode==='random'?'随机地图':mapName(options.maps[seat.index]||'0')}</div>
      </article>
     {/each}
    </div>
   </div>
   <footer class="table-footer">{#if room}{#if locked}<p>观众可以查看桌面公共信息。</p>{:else if host}<div><b>{occupied===room.capacity?'所有席位已就位':'等待园长到齐'}</b><p>{dirty?'设置有修改，请先保存再开局。':occupied===room.capacity?'规则确认后，由你开始对局。':`还剩 ${room.capacity-occupied} 个空席，可邀请朋友或安排机器人。`}</p></div><button class="primary start-button" disabled={busy||dirty||occupied!==room.capacity} on:click={start}>开始对局 →</button>{:else}<div><b>等待房主开始</b><p>开局后会自动进入游戏桌面。</p></div>{/if}{:else}<div><b>先建房，再安排座位</b><p>所有人准备好后，由房主开始。</p></div><button class="primary start-button" disabled={busy||!name.trim()||!validPool} on:click={create}>创建{mode==='local'?'本机':'联机'}房间 →</button>{/if}</footer>
  </main>

  <aside class="room-card room-settings"><div class="settings-heading"><h2>房间设置</h2><span>{locked?'已锁定':host?'房主可修改':'房主设置'}</span></div>
   <fieldset disabled={busy||locked||!host}>
    <label>操作超时后自动由AI接管<select bind:value={timeoutSeconds} disabled={!features.timeoutAI}><option value={0}>关闭</option>{#each [30,60,120,180,300,600] as seconds}<option value={seconds}>{seconds} 秒</option>{/each}</select><small>{features.timeoutAI?'开局后锁定；每次有效操作重新计时，刷新不会重置。':'当前服务尚未启用，需本局结束后更新服务。'}</small></label><div class="setting"><b>对局人数</b><div class="segments">{#each [2,3,4] as n}<button aria-pressed={capacity===n} on:click={()=>resize(n)}>{n} 人</button>{/each}</div></div>
    <div class="setting"><b>游戏版本</b><div class="segments"><button aria-pressed={options.ruleset==='base'} on:click={()=>options.ruleset='base'}>基础版</button><button aria-pressed={options.ruleset==='marine'} on:click={()=>options.ruleset='marine'}>海洋世界</button></div></div>
    {#if options.ruleset==='marine'}<label>行动卡准备<select bind:value={options.actionCards}><option value="draft">海洋变体轮抽</option><option value="base">基础五张行动卡</option></select></label>{/if}
    <div class="setting"><b>推广卡</b><div class="segments"><button aria-pressed={options.promoPacks?.includes('arcade')??false} on:click={()=>togglePromo('arcade')}>游戏厅</button><button aria-pressed={options.promoPacks?.includes('dice-tower-2024')??false} on:click={()=>togglePromo('dice-tower-2024')}>水豚与宣传团队</button></div></div>
    <div class="setting"><b>玩家互动</b><div class="segments"><button aria-pressed={!options.peaceful} on:click={()=>options.peaceful=false}>标准 · 含攻击</button><button aria-pressed={!!options.peaceful} on:click={()=>options.peaceful=true}>和平模式</button></div></div>
    <label>地图安排<select bind:value={options.mapMode}><option value="chosen">各席自选</option><option value="random">随机地图池</option></select></label>
    <button class="map-toggle" aria-expanded={showMaps} on:click={()=>showMaps=!showMaps}>{showMaps?'收起地图选择':'选择地图'} <span>{showMaps?'−':'＋'}</span></button>
    {#if showMaps}<div class="map-picker"><MatchMapPicker {catalog} {capacity} mode={options.mapMode} bind:maps={options.maps} bind:pool={options.mapPool} bind:duplicates={options.allowDuplicateMaps}/></div>{:else}<p class="map-summary">{options.mapMode==='chosen'?options.maps.slice(0,capacity).map(mapName).join(' · '):`${options.mapPool.length} 张地图候选 · ${options.allowDuplicateMaps?'允许重复':'不重复'}`}</p>{/if}
    {#if !room}<label>随机种子 · 可留空<input inputmode="numeric" bind:value={seed} placeholder="每局随机"/></label>{/if}
    <label>机器人思考深度 (2–4人){gen4Eligible?' · Arkos 1.8 Gen4_Titan v4.3':''}<select class="lobby-budget-select" bind:value={botBudget}>{#each budgetOptions as opt (opt.value)}<option value={opt.value}>{opt.label}</option>{/each}</select><small>{gen4Eligible?'已满足双人海洋轮抽 10 图（0/A/1a–8a，含异图）条件：纯 Map0 使用 Arkos 1.8 Map0 3B，异图与其余 9 图按席位路由 10/10 全完备 Map*-Pro 1B 专精，并启用 MacroSearch v4.3 5 档（low 无搜索 / medium macrofast / high macropro / max studentT_v64 / ultra Gen4_Titan）。':'当前使用通用 Arkos 1.9 Universal 600M + MacroSearch v4.3 / v4.3-MP（2P 完整 v4.3，3P/4P 多人 v4.3-MP，GPU 单步 ~0.2–1.5s）；满足双人海洋轮抽 10 图（0/A/1a–8a）标准局时自动切换 Arkos 1.8 + MacroSearch v4.3（5 档）。'}</small></label>
    <label>AI 算力模式<select class="lobby-compute-select" bind:value={botCompute}>{#each COMPUTE_MODE_OPTIONS as opt (opt.value)}<option value={opt.value}>{opt.label}</option>{/each}</select><small>{gen4Eligible?(botCompute==='cpu'?'纯 CPU 单步参考：macrofast 约 0.5–1.5s / macropro 约 10–20s / studentT_v64 约 30–60s / Gen4_Titan 约 40–90s（慢棋勉强）。':'GPU boost 单步参考：macrofast <0.05s / macropro ~0.3–0.6s / studentT_v64 ~0.8–1.5s / Gen4_Titan ~1–2s（完全实时）。'):'GPU boost 使用 WSL2 ROCm 显卡加速搜索；纯 CPU 全程仅用 CPU 推理。'}</small></label>
   </fieldset>
   {#if room&&!locked&&host}<button class="primary save-button" disabled={busy||!validPool} on:click={persist}>保存房间设置</button>{:else if room&&!locked&&!spectator&&options.mapMode==='chosen'}<label>你的地图<select value={options.maps[room.you]||'0'} disabled={busy} on:change={e=>ownMap(e.currentTarget.value)}>{#each catalog as map}<option value={map.id}>{map.nameZh}</option>{/each}</select></label>{/if}
   <div class="settings-note"><GameIcon kind="animals" size={23}/><p>机器人可在空席入座。对局中可查看实时提示，结束后回顾自己的决策。</p></div><details class="rules-note"><summary>规则说明</summary><p>基础与海洋完整牌池、地图和攻击效果已接通。部分组合采用公示暂定裁定；遇到未接入的组合会明确提示。</p></details>
  </aside>
 </div>
 <section class="room-card saves-manager" aria-label="服务器存档管理">
  <div class="saves-header">
   <div><h2>服务器存档 ({saves.length})</h2><small>管理本服保存的房间记录，支持续玩、导出 JSON 或清理。</small></div>
   <div class="saves-toolbar"><button disabled={savesLoading||busy} on:click={loadSaves}>{savesLoading?'刷新中…':'刷新'}</button>{#if saves.length}<button class="danger-btn" disabled={busy} on:click={wipeSaves}>清空全部存档</button>{/if}</div>
  </div>
  {#if saves.length}
   <div class="saves-list">
    {#each saves as item (item.code)}
     <div class="save-row">
      <div class="save-meta">
       <strong>{item.code}</strong>
       <span>{item.names.join(' vs ')||`${item.capacity}人房`}</span>
       <small>{item.phase==='ended'?'已终局':item.started?`进行中 · 回合 ${item.turn}`:'等待开局'} · 事件 {item.events} · {new Date(item.updatedAt).toLocaleString()}</small>
      </div>
      <div class="save-actions">
       <button disabled={busy} on:click={()=>openSave(item.code)}>打开</button>
       <a class="export-link" href={`/api/saves/${item.code}/export`} download={`${item.code}.json`}>导出</a>
       <button class="danger-btn" disabled={busy} on:click={()=>removeSave(item.code)}>删除</button>
      </div>
     </div>
    {/each}
   </div>
  {:else}<p>暂无服务器存档。</p>{/if}
 </section>
 {#if error}<p role="alert" class="feedback error">{error}</p>{/if}{#if notice}<p role="status" class="feedback">{notice}</p>{/if}
</section>

<style>
 .room-lobby{border:0;box-shadow:none;--ink:#29453d;--muted:#738178;--green:#276b57;max-width:1776px;margin:0 auto;padding:30px 28px 24px;color:var(--ink)}.room-lobby .lobby-heading{background:transparent;border:0;padding:0;display:flex;align-items:center;justify-content:space-between;gap:20px;margin-bottom:24px}.lobby-heading small{font-size:10px;letter-spacing:2.5px;color:var(--muted)}h1{color:var(--ink);font-size:28px;font-weight:650;letter-spacing:1px;margin:9px 0}p{font-size:12px;line-height:1.65;color:var(--muted);margin:8px 0}h2{font-size:15px;margin:0}h3{font-size:17px;margin:10px 0 0}.heading-tags{display:flex;gap:8px;align-items:center}.heading-tags span,.table-status{padding:7px 12px;border-radius:20px;background:#e6ece4;font-size:11px;white-space:nowrap}.heading-tags .role-tag{background:#dbeadd;color:#276b57}.lobby-grid{display:grid;grid-template-columns:240px minmax(580px,1fr) 310px;gap:22px;align-items:start}.room-social{display:grid;gap:18px}.room-card{background:#fffdf6;border:1px solid #dce1d6;border-radius:14px;padding:21px;box-shadow:0 3px 14px #284e3410}.room-card h2{margin-bottom:18px}.room-code{display:block;letter-spacing:3px;font-size:25px;margin:13px 0 19px;font-weight:700}.room-card small{font-size:11px;color:var(--muted)}button,input,select{font:inherit;font-size:12px;box-sizing:border-box;border-radius:7px}button{min-height:36px;background:#f4f5eb;color:var(--ink);border:1px solid #d4dcce;padding:8px 12px;cursor:pointer;font-weight:600;transition:background .15s}button:hover:enabled{background:#e7eee1}button.primary{background:var(--green);border-color:var(--green);color:white}button.primary:hover:enabled{background:#205744}button:disabled{opacity:.48;cursor:default}input,select{width:100%;min-height:38px;border:1px solid #d4dccc;background:#fffef9;color:var(--ink);padding:8px 10px}label{display:grid;gap:7px;font-size:12px;font-weight:600}label.check{display:flex;align-items:center;gap:7px;font-weight:400}.check input{width:15px;min-height:15px;accent-color:var(--green)}.invitation-card>button,.spectators>button,.join-card>button{width:100%;margin-bottom:9px}.invitation-card input{font-size:10px;min-height:33px}.spectators h2{display:flex;justify-content:space-between}.spectators h2 span{color:var(--muted);font-size:12px}.spectator-person{display:flex;gap:9px;align-items:center;margin:12px 0;font-size:12px}.spectator-person small{margin-left:auto}.small-avatar{width:28px;height:28px;display:grid;place-items:center;background:#e7eddf;border-radius:50%;color:var(--green)}.another-room button{width:100%}.another-room p{font-size:10px;margin-bottom:0}.setting>b{font-size:12px;font-weight:600}.host-note{padding:0 12px;margin:0}.identity-card{display:grid;gap:17px}.identity-card h2{margin:0}.join-card label{margin-bottom:13px}.remote-help{font-size:11px;padding:0 12px;color:var(--muted)}summary{cursor:pointer}.table-room{overflow:hidden;border-radius:17px;border:1px solid #d5ddce;background:#f2f3e9;box-shadow:0 6px 30px #284e3410}.table-heading{display:flex;justify-content:space-between;align-items:center;padding:21px 25px;background:#fafbf4;border-bottom:1px solid #e0e4d9}.table-heading small{display:block;font-size:10px;color:var(--muted);margin-bottom:5px}.table-stage{position:relative;min-height:590px;display:flex;align-items:center;justify-content:center;padding:64px 30px;box-sizing:border-box;background:radial-gradient(ellipse at center,#e0e6d5,#f0f2e8 73%)}.table-felt{position:absolute;inset:82px 76px;display:flex;flex-direction:column;align-items:center;justify-content:center;border:9px solid #b5a77b;outline:1px solid #c3b990;border-radius:150px;background:radial-gradient(ellipse at top,#52775c,#325a44);box-shadow:inset 0 0 0 2px #71926a,inset 0 5px 40px #102e392e,0 12px 25px #1e392926;color:#f7efd6;gap:13px}.table-felt strong{font-size:23px;letter-spacing:4px;font-weight:600}.table-felt>span{font-size:11px;letter-spacing:2px}.table-felt small{font-size:10px;color:#c8d8bc;margin-top:4px}.seat-grid{position:relative;z-index:1;display:grid;grid-template-columns:repeat(2,220px);gap:clamp(125px,17vw,270px)}.seat-card{background:#fffdf5;border:1px solid #d9ddca;border-radius:12px;box-shadow:0 5px 18px #22392324;text-align:center;overflow:hidden;padding:16px 15px 0;box-sizing:border-box;min-height:259px}.seat-card.you{border-color:#559576;box-shadow:0 0 0 2px #6b9b721f,0 5px 18px #22392324}.seat-card.empty{background:#fbfcf1ed;border-style:dashed}.seat-top{display:flex;align-items:center;justify-content:space-between;font-size:10px;color:var(--muted)}.seat-top small{font-size:9px;border-radius:10px;background:#e9efdf;padding:4px 7px}.seat-avatar{display:grid;place-items:center;width:48px;height:48px;background:#e5edda;color:#436b4d;border-radius:50%;margin:17px auto 0;font-size:20px;font-weight:500;border:1px solid #cfdbbf}.bot-avatar{background:#dce8e7;color:#33746d}.seat-card p{font-size:10px;margin:6px 0 16px}.seat-actions{display:flex;justify-content:center;gap:5px;min-height:35px;align-items:center}.seat-actions button{min-height:32px;padding:6px 8px;font-size:10px}.seat-actions span{color:#84907c;font-size:10px}.seat-map{border-top:1px solid #e8eadc;margin:15px -15px 0;padding:10px;background:#f6f7ec;font-size:10px;color:#7c8a6e}.seat-grid.many{grid-template-columns:repeat(2,220px);column-gap:clamp(125px,17vw,270px);row-gap:24px}.many .third{grid-column:1 / -1;justify-self:center;width:220px}.four-seats{min-height:660px;padding:32px 30px}.four-seats .table-felt{inset:110px 76px}.many .seat-card{min-height:255px}.table-footer{display:flex;justify-content:space-between;align-items:center;gap:20px;padding:20px 25px;background:#fafbf4;border-top:1px solid #dde3d5}.table-footer b{font-size:12px}.table-footer p{margin:5px 0 0;font-size:11px}.start-button{min-width:160px;min-height:43px}.settings-heading{display:flex;align-items:center;justify-content:space-between;margin-bottom:20px}.settings-heading h2{margin:0}.settings-heading span{font-size:10px;color:var(--muted)}fieldset{border:0;padding:0;margin:0;display:grid;gap:20px;min-width:0}fieldset:disabled{opacity:.7}.setting{display:grid;gap:8px}.segments{display:flex;gap:5px}.segments button{flex:1;min-width:0;padding:8px 5px;font-size:11px}.segments button[aria-pressed=true]{background:#e1ecdc;color:#306546;border-color:#92b28a;box-shadow:inset 0 0 0 1px #bdd0b4}.map-toggle{display:flex;justify-content:space-between;background:#fafcf3;font-weight:500}.map-summary{font-size:11px;margin:-10px 0 0}.map-picker{max-height:350px;overflow:auto;margin:0 -10px;padding:0 10px}.save-button{width:100%;margin-top:20px}.settings-note{display:flex;gap:10px;align-items:flex-start;border-top:1px solid #e4e8dd;padding-top:17px;margin-top:22px}.settings-note p{font-size:11px;margin:0}.rules-note{font-size:10px;color:var(--muted);margin-top:16px}.rules-note p{font-size:10px}.feedback{padding:12px 18px;background:#e5eee1;border-radius:8px}.feedback.error{color:#a63d35;background:#f9e9e2}
 @media(min-width:1900px){.table-stage{min-height:640px}.table-stage.four-seats{min-height:700px}.seat-grid{gap:clamp(125px,17vw,300px)}.seat-grid.many{column-gap:clamp(125px,17vw,300px);row-gap:30px}}
 @media(max-width:1400px){.lobby-grid{grid-template-columns:205px minmax(430px,1fr) 270px;gap:15px}.room-lobby{padding:24px 16px}.room-card{padding:17px}.seat-grid,.seat-grid.many{grid-template-columns:repeat(2,190px);column-gap:55px}.seat-card{padding-left:10px;padding-right:10px}.seat-map{margin-left:-10px;margin-right:-10px}.many .third{width:190px}.table-felt{inset:75px 48px}.four-seats .table-felt{inset:110px 48px}.table-felt strong{font-size:18px;letter-spacing:2px}}
 @media(max-width:1080px){.lobby-grid{grid-template-columns:minmax(430px,1fr) 270px}.room-social{grid-column:1 / -1;display:flex;flex-wrap:wrap;align-items:start}.room-social>.room-card{flex:1;min-width:200px}.host-note,.remote-help{flex-basis:100%}.heading-tags{flex-wrap:wrap;justify-content:flex-end}}
 @media(max-width:740px){.room-lobby{padding:18px 10px}.lobby-heading{align-items:start}h1{font-size:20px}.heading-tags{display:none}.lobby-grid{display:flex;flex-direction:column;gap:16px}.room-social,.table-room,.room-settings{width:100%;box-sizing:border-box}.room-social{display:grid;grid-template-columns:1fr}.table-stage{min-height:430px;padding:30px 10px}.seat-grid,.seat-grid.many{grid-template-columns:repeat(2,minmax(135px,180px));gap:20px}.seat-card{min-height:240px}.many .third{width:180px}.four-seats{min-height:560px}.table-felt,.four-seats .table-felt{inset:40px 35px}.table-felt strong,.table-felt>span,.table-felt small{display:none}.seat-card h3{font-size:14px}.seat-actions{flex-wrap:wrap}.seat-actions button{font-size:9px}.table-heading,.table-footer{padding:16px}.table-status{font-size:9px;padding:6px}.table-footer{gap:10px}.start-button{min-width:130px;font-size:11px}.room-settings fieldset{grid-template-columns:1fr 1fr}.room-settings .map-picker{grid-column:1 / -1}}
 @media(max-width:520px){.room-settings fieldset{grid-template-columns:minmax(0,1fr)}.seat-grid,.seat-grid.many{grid-template-columns:minmax(0,1fr);gap:14px}.many .third{width:100%}.seat-card{min-height:0}.table-footer{flex-direction:column;align-items:stretch}.start-button{width:100%}}
 .saves-manager{margin-top:22px}.saves-header{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:10px;margin-bottom:12px}.saves-header h2{margin:0}.saves-toolbar{display:flex;gap:8px}.saves-list{display:grid;gap:8px;max-height:280px;overflow:auto}.save-row{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:10px;padding:10px 12px;border:1px solid #dde3d5;border-radius:8px;background:#fafbf4}.save-meta{display:grid;gap:2px}.save-meta strong{letter-spacing:1.5px;font-size:13px}.save-meta span{font-size:12px}.save-actions{display:flex;gap:6px;align-items:center}.save-actions button,.export-link{min-height:30px;padding:4px 10px;font-size:11px;border-radius:6px;border:1px solid #d4dcce;background:#f4f5eb;color:var(--ink);text-decoration:none;display:inline-flex;align-items:center;font-weight:600}.export-link:hover{background:#e7eee1}.danger-btn{border-color:#dfb5b0;background:#fbf0ee;color:#9b2f26}.danger-btn:hover:enabled{background:#f5dcd8}
</style>
