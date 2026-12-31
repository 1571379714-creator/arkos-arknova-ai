<script lang="ts">
 import type {Envelope,RoomSeat,HealthMeta,BotPresetMeta} from './types';
 import GameIcon from './GameIcon.svelte';
 import MatchMapPicker from './MatchMapPicker.svelte';
 import LocaleSwitch from './LocaleSwitch.svelte';
 import {roomOptionsKey as settingsKey} from './room-options';
 import {locale,t,mapNameL,trServer} from './i18n';
 import type {MapDefinition,GameOptions} from './map-types';

 export let catalog:MapDefinition[]=[];
 export let room:Envelope|null=null;
 export let token='';
 export let health:HealthMeta|null=null;
 export let onroom:(d:any)=>void=()=>{};
 export let onnewroom:()=>void=()=>{};

 type PresetOption={id:string;labelZh:string;labelEn:string;descZh:string;descEn:string};
 const DEFAULT_PRESETS:PresetOption[]=[
  {id:'legacy-full',labelZh:'经典启发（简单）',labelEn:'Legacy Heuristic (Easy)',descZh:'冻结版 R3/R8 启发式基线（后台 Worker + fastclone）',descEn:'Frozen R3/R8 heuristic baseline (Web Worker + fastclone)'},
  {id:'h2-fast',labelZh:'Arkos-H2 极速',labelEn:'Arkos-H2 Fast',descZh:'完整行动闭环 + 2.2 机制模块（桌面约 20–40ms）',descEn:'Layer-1 full-action closure + 2.2 modules (~20–40ms desktop)'},
  {id:'h2-balanced',labelZh:'Arkos-H2 均衡（推荐）',labelEn:'Arkos-H2 Balanced (Default)',descZh:'双层 2 回合战术束搜索 + 2.2 价值核（桌面约 60–110ms）',descEn:'2-turn tactical beam + 2.2 value kernel (~60–110ms desktop)'},
  {id:'h2-strong',labelZh:'Arkos-H2 强力',labelEn:'Arkos-H2 Strong',descZh:'深度 2 回合束 + 终局精确搜索（桌面约 140–240ms）',descEn:'Deep 2-turn beam + exact endgame search (~140–240ms desktop)'},
 ];

 function resolvePresetOptions(h:HealthMeta|null):PresetOption[]{
  if(!h?.botPresets?.length)return DEFAULT_PRESETS;
  const known=new Map(DEFAULT_PRESETS.map(p=>[p.id,p]));
  const out:PresetOption[]=[];
  for(const item of h.botPresets){
   const id=typeof item==='string'?item:(item as BotPresetMeta).id;
   if(!id)continue;
   const base=known.get(id);
   if(typeof item==='string'){
    out.push(base||{id,labelZh:id,labelEn:id,descZh:'',descEn:''});
   }else{
    out.push({
     id,
     labelZh:item.nameZh||base?.labelZh||item.name||id,
     labelEn:item.nameEn||base?.labelEn||item.name||id,
     descZh:item.descriptionZh||base?.descZh||item.description||'',
     descEn:item.descEn||item.descriptionEn||base?.descEn||item.description||'',
    });
   }
  }
  return out.length?out:DEFAULT_PRESETS;
 }

 let name='园长',seed='',error='',notice='',synced='';
 let busy=false,showMaps=false;let mode:'ai'|'local'='ai';let capacity=2;let seats:RoomSeat[]=[];
 let botPreset='h2-balanced';
 let userPickedPreset=false;
 let options:GameOptions={playMode:'early-access',rulesProfile:'bga',ruleset:'marine',peaceful:false,actionCards:'draft',mapMode:'chosen',maps:['0','0'],mapPool:['0','A'],allowDuplicateMaps:true};

 $: presetOptions=resolvePresetOptions(health);
 $: defaultPreset=health?.defaultBotPreset||(presetOptions.some(p=>p.id==='h2-balanced')?'h2-balanced':presetOptions[0]?.id||'h2-balanced');
 $: if(!room&&!userPickedPreset&&presetOptions.some(p=>p.id===defaultPreset)){botPreset=defaultPreset}
 $: selectedPresetObj=presetOptions.find(p=>p.id===botPreset)||presetOptions[0];
 $: h2ModeMask=health?.h2ModeMask;
 $: modeBit=(()=>{
  if(capacity===2){
   if(options.ruleset==='base')return 1<<2;
   return options.actionCards==='draft'?(1<<0):(1<<1);
  }
  if(capacity===3){
   if(options.ruleset==='base')return 1<<5;
   return options.actionCards==='draft'?(1<<3):(1<<4);
  }
  if(options.ruleset==='marine'&&options.actionCards==='draft')return 1<<6;
  return 1<<7;
 })();
 $: requiredMask=options.peaceful?(modeBit|(1<<8)):modeBit;
 $: isH2Preset=botPreset.startsWith('h2-');
 $: isH2ModeCovered=h2ModeMask!==undefined&&h2ModeMask>0&&((h2ModeMask&requiredMask)===requiredMask);
 $: isH2ValueNetActive=isH2Preset&&isH2ModeCovered;
 $: isH2MechFallback=isH2Preset&&h2ModeMask!==undefined&&!isH2ValueNetActive;
 $: h2PhaseLabel=(h2ModeMask!==undefined&&(h2ModeMask&0x1FF)===0x1FF)?'Arkos 2.2 Universal':'Arkos 2.2 (1.80B)';

 $: revisionKey=room?`${room.code}:${room.configRevision??0}:${room.botPreset??''}`:'';
 $: if(room&&revisionKey!==synced){
  synced=revisionKey;
  capacity=room.capacity;
  botPreset=room.botPreset||defaultPreset;
  if(room.options)options={...options,...room.options,promoPacks:[...(room.options.promoPacks||[])],maps:[...(room.options.maps||[])],mapPool:[...(room.options.mapPool||[])]};
 }
 $: host=room?(room.isHost??room.you===0):true;
 $: locked=!!room?.started;
 $: seats=room?.seats??Array.from({length:room?.capacity??capacity},(_,index)=>({index,name:index===0?name:(mode==='ai'?t($locale,`WASM 机器人 ${index+1}`,`WASM Bot ${index+1}`):t($locale,`训练员 ${index+1}`,`Player ${index+1}`)),kind:index===0?'human':(mode==='ai'?'bot':'human'),isYou:index===0}));
 $: occupied=seats.filter(s=>s.kind!=='empty').length;
 $: validPool=options.mapMode==='chosen'||options.mapPool.length>=(options.allowDuplicateMaps?1:capacity);
 $: dirty=!!room&&!!room.options&&(capacity!==room.capacity||botPreset!==(room.botPreset||defaultPreset)||settingsKey(gameOptions(options,capacity))!==settingsKey(room.options));

 function resize(n:number){capacity=n;options={...options,maps:Array.from({length:n},(_,i)=>options.maps[i]||'0')}}
 function gameOptions(selectedOptions=options,count=capacity){return {...selectedOptions,maps:selectedOptions.maps.slice(0,count),promoPacks:selectedOptions.promoPacks?.length?selectedOptions.promoPacks:undefined,actionCards:selectedOptions.ruleset==='marine'?selectedOptions.actionCards:'base'}}
 function togglePromo(pack:string){const packs=options.promoPacks||[];options={...options,promoPacks:packs.includes(pack)?packs.filter(id=>id!==pack):[...packs,pack]}}
 async function api(path:string,body:unknown){const r=await fetch(path,{method:'POST',headers:{'Content-Type':'application/json',...(token?{Authorization:`Bearer ${token}`}:{})},body:JSON.stringify(body)});const d=await r.json();if(!r.ok)throw Error(d.error||t($locale,'操作失败','Operation failed'));return d}
 async function run(action:()=>Promise<void>){busy=true;error='';notice='';try{await action()}catch(e){error=e instanceof Error?e.message:String(e)}finally{busy=false}}
 function receive(next:Envelope){room=next;onroom({token,room:next})}
 function createAndStart(){return run(async()=>{const d=await api('/api/rooms',{name,capacity,timeoutSeconds:0,local:mode==='local',bots:mode==='ai'?capacity-1:0,botPreset,role:'player',...(seed?{seed:Number(seed)}:{}),options:gameOptions()});token=d.token;room=d.room;const started=await api(`/api/rooms/${d.room.code}/start`,{});room=started;onroom({token:d.token,localTokens:d.localTokens,room:started})})}
 function createDraft(){return run(async()=>{const d=await api('/api/rooms',{name,capacity,timeoutSeconds:0,local:mode==='local',bots:mode==='ai'?capacity-1:0,botPreset,role:'player',...(seed?{seed:Number(seed)}:{}),options:gameOptions()});token=d.token;room=d.room;onroom(d)})}
 function bot(seat:number,action:'add'|'remove'){return run(async()=>{if(room)receive(await api(`/api/rooms/${room.code}/bots`,{expected:room.configRevision,seat,action}))})}
 function persist(){return run(async()=>{if(room){receive(await api(`/api/rooms/${room.code}/options`,{expected:room.configRevision,capacity,timeoutSeconds:0,botPreset,options:gameOptions()}));notice=t($locale,'对局设置已保存','Match settings saved')}})}
 function start(){return run(async()=>{if(room)receive(await api(`/api/rooms/${room.code}/start`,{}))})}
 function mapName(id:string){const found=catalog.find(m=>m.id===id);return mapNameL(found||id,$locale)}
 function presetLabel(p:PresetOption){return $locale==='en'?p.labelEn:p.labelZh}
 function presetDesc(p:PresetOption){return $locale==='en'?p.descEn:p.descZh}
</script>

<section class="room-lobby" aria-label={t($locale,'离线对局大厅','Offline Match Lobby')}>
 <header class="lobby-heading">
  <div>
   <small>ARK NOVA · OFFLINE WASM WORKER EDITION</small>
   <h1>{room?t($locale,'方舟动物园 · 离线准备室','Ark Nova · Offline Lobby'):t($locale,'开始一局方舟动物园','Start an Ark Nova Match')}</h1>
   <p>{room?t($locale,'确认各席位、AI 难度与地图设置后即可开局（纯浏览器 Web Worker 本地运行）。','Confirm seats, AI difficulty, and maps to start (runs locally in Web Worker WASM).'):t($locale,'零后端纯静态 WASM 离线版：内置 Arkos-H2 后台 Worker AI，支持 2–4 人、全 25 图与海洋世界。','Zero-backend static WASM edition with background Web Worker Arkos-H2 AI, 2–4P, all 25 maps & Marine Worlds.')}</p>
  </div>
  <div class="heading-tags">
   <span>{options.ruleset==='marine'?t($locale,'海洋世界','Marine Worlds'):t($locale,'基础版','Base Game')}</span>
   <span>{t($locale,`${room?.capacity??capacity} 人桌`,`${room?.capacity??capacity}P Table`)}</span>
   <span class="role-tag">{selectedPresetObj?presetLabel(selectedPresetObj):botPreset}</span>
   <LocaleSwitch/>
  </div>
 </header>
 <div class="lobby-grid">
  <aside class="room-social">
   {#if room}
    <section class="room-card offline-card">
     <small>{t($locale,'当前离线对局','CURRENT OFFLINE MATCH')}</small>
     <h2>{t($locale,'已准备就绪','Ready to Start')}</h2>
     <p>{t($locale,'本局状态实时写穿保存至浏览器本地 localStorage，刷新页面可自动继续，不依赖远程服务器。','Match state persists automatically via write-through browser localStorage and survives reloads without a server.')}</p>
     <button disabled={busy} on:click={onnewroom}>{t($locale,'放弃准备，另开新局','Discard & New Match')}</button>
    </section>
   {:else}
    <section class="room-card identity-card">
     <h2>{t($locale,'对局模式','Match Mode')}</h2>
     <label>{t($locale,'你的称呼','Your Name')}<input maxlength="24" bind:value={name} placeholder={t($locale,'例如：园长','e.g. Director')}/></label>
     <div class="segments">
      <button aria-pressed={mode==='ai'} on:click={()=>mode='ai'}>{t($locale,'人机对战 (VS AI)','VS AI')}</button>
      <button aria-pressed={mode==='local'} on:click={()=>mode='local'}>{t($locale,'本机多席热座','Local Hotseat')}</button>
     </div>
     {#if mode==='ai'}
      <p>{t($locale,`1 位玩家 + ${capacity-1} 位内置 WASM 后台机器人，零权重下载、点击即开局，主线程 60fps 零卡顿。`,`1 human + ${capacity-1} built-in Web Worker AI bot(s). Zero downloads, instant start, smooth 60fps UI.`)}</p>
     {:else}
      <p>{t($locale,`同一浏览器自由切换 ${capacity} 个席位，适合单人多开推演或同屏试玩。`,`Switch freely across ${capacity} seats in one browser for solo practice or pass-and-play.`)}</p>
     {/if}
    </section>
   {/if}
   <section class="room-card arkos-card">
    <small>ARKOS-H2 &amp; FULL NEURAL AI</small>
    <h2>{t($locale,'内置 Arkos-H2 · 完整神经网络版','Built-in Arkos-H2 & Full Neural AI')}</h2>
    <p>{t($locale,'当前静态版在浏览器 Web Worker 内运行纯 Go 引擎 + Arkos-H2（免下载、秒开）。如需体验完整 <b>Arkos 2.0 / 2.2</b> 满血神经网络与多世界搜索，可前往 GitHub 仓库下载权重本地运行。','This static build runs pure Go WASM + Arkos-H2 in a Web Worker (zero weight download). For full neural-net Arkos 2.0 / 2.2 with search, run locally from GitHub.')}</p>
    <a class="gh-link" href="https://github.com/1571379714-creator/arkos-arknova-ai/blob/main/README_ZH.md" target="_blank" rel="noreferrer">{t($locale,'查看说明文档 ↗','Read Guide ↗')}</a>
    <a class="gh-link subtle-link" href="https://github.com/1571379714-creator/arkos-arknova-ai/releases" target="_blank" rel="noreferrer">{t($locale,'下载预训练模型 Releases ↗','Model Releases ↗')}</a>
   </section>
  </aside>

  <main class="table-room">
   <div class="table-heading">
    <div>
     <small>{room?t($locale,'离线准备室','OFFLINE LOBBY'):t($locale,'新对局预览','NEW MATCH PREVIEW')}</small>
     <h2>{locked?t($locale,'对局已开始','Match In Progress'):room?t($locale,'核对席位与地图','Confirm Seats & Maps'):t($locale,'选好规则与难度，直接开打','Pick Rules & AI Difficulty to Play')}</h2>
    </div>
    <span class="table-status">{room?t($locale,`${occupied} / ${room.capacity} 席已就位`,`${occupied} / ${room.capacity} Seated`):t($locale,`${capacity} 人 · ${mode==='ai'?'人机对战':'本机多席'}`,`${capacity}P · ${mode==='ai'?'VS AI':'Hotseat'}`)}</span>
   </div>
   <div class="table-stage" class:four-seats={seats.length>2} class:three-seats={seats.length===3}>
    <div class="table-felt">
     <GameIcon kind={options.ruleset==='marine'?'sea_animal':'animals'} size={74}/>
     <strong>ARK NOVA</strong>
     <span>{$locale==='en'?'OFFLINE WASM TABLE':'方 舟 动 物 园'}</span>
     <small>{options.ruleset==='marine'?t($locale,'海洋世界','Marine Worlds'):t($locale,'基础版','Base Game')} · {options.peaceful?t($locale,'和平模式','Peaceful'):t($locale,'标准互动','Standard')}</small>
    </div>
    <div class="seat-grid" class:many={seats.length>2}>
     {#each seats as seat (seat.index)}
      <article class="seat-card" class:empty={seat.kind==='empty'&&!!room} class:you={seat.isYou} class:third={seats.length===3&&seat.index===2}>
       <div class="seat-top">
        <span>{t($locale,`座位 ${seat.index+1}`,`Seat ${seat.index+1}`)}</span>
        <small>{seat.kind==='bot'?(selectedPresetObj?presetLabel(selectedPresetObj):'WASM AI'):seat.isYou?t($locale,'你的座位','Your Seat'):t($locale,'本机席位','Local Seat')}</small>
       </div>
       <div class="seat-avatar" class:bot-avatar={seat.kind==='bot'}>{seat.kind==='bot'?'◆':seat.name?seat.name.slice(0,1):'＋'}</div>
       <h3>{seat.name}</h3>
       <p>{seat.kind==='bot'?t($locale,'后台 Web Worker 自动思考','Runs asynchronously in Web Worker'):seat.isYou?t($locale,'准备好你的动物园了吗？','Ready to build your zoo?'):t($locale,'同屏切换操作席位','Local pass-and-play seat')}</p>
       <div class="seat-actions">
        {#if room&&!locked}
         {#if seat.kind==='empty'&&host}<button class="primary" disabled={busy} on:click={()=>bot(seat.index,'add')}>{t($locale,'安排机器人','Add Bot')}</button>
         {:else if seat.kind==='bot'&&host}<button disabled={busy} on:click={()=>bot(seat.index,'remove')}>{t($locale,'移除机器人','Remove Bot')}</button>
         {:else}<span>{t($locale,'已就位','Ready')}</span>{/if}
        {:else if locked}<span>{t($locale,'正在对局','Playing')}</span>
        {:else}<span>{seat.kind==='bot'?t($locale,'开局自动补位','Auto-assigned'):t($locale,'开局即可操作','Ready on start')}</span>{/if}
       </div>
       <div class="seat-map">{options.mapMode==='random'?t($locale,'随机地图','Random Map'):mapName(options.maps[seat.index]||'0')}</div>
      </article>
     {/each}
    </div>
   </div>
   <footer class="table-footer">
    {#if room}
     {#if locked}<p>{t($locale,'对局进行中。','Match is in progress.')}</p>
     {:else}
      <div>
       <b>{occupied===room.capacity?t($locale,'所有席位已就位','All Seats Ready'):t($locale,'请补齐空席','Fill Remaining Seats')}</b>
       <p>{dirty?t($locale,'设置有修改，请先保存再开局。','Unsaved changes — save settings before starting.'):occupied===room.capacity?t($locale,'规则确认后即可进入游戏桌面。','Settings confirmed. Enter the table whenever ready.'):t($locale,`还剩 ${room.capacity-occupied} 个空席，请先安排机器人。`,`${room.capacity-occupied} open seat(s) left — add AI bots first.`)}</p>
      </div>
      <button class="primary start-button" data-testid="lobby-start-btn" disabled={busy||dirty||occupied!==room.capacity} on:click={start}>{t($locale,'开始对局 →','Start Match →')}</button>
     {/if}
    {:else}
     <div>
      <b>{t($locale,'离线零后端 · 即点即玩','Offline & Zero-Backend')}</b>
      <p>{t($locale,'右侧可选 4 档 AI 难度、2–4 人、基础/海洋版与全 25 图。','Pick from 4 AI tiers, 2–4P, Base/Marine Worlds, and all 25 maps on the right.')}</p>
     </div>
     <div class="footer-actions">
      <button data-testid="lobby-draft-btn" disabled={busy||!name.trim()||!validPool} on:click={createDraft}>{t($locale,'先建桌微调','Create Lobby')}</button>
      <button class="primary start-button" data-testid="lobby-start-btn" disabled={busy||!name.trim()||!validPool} on:click={createAndStart}>{mode==='local'?t($locale,'立即开始本机多席 →','Start Hotseat →'):t($locale,'立即开始人机对局 →','Start VS AI →')}</button>
     </div>
    {/if}
   </footer>
  </main>

  <aside class="room-card room-settings">
   <div class="settings-heading"><h2>{t($locale,'对局设置','Match Settings')}</h2><span>{locked?t($locale,'已锁定','Locked'):t($locale,'自由配置','Customizable')}</span></div>
   <fieldset disabled={busy||locked||!host}>
    <label>
     {t($locale,'AI 难度预设','AI Difficulty Preset')}
     <select data-testid="lobby-preset-select" bind:value={botPreset} on:change={()=>{userPickedPreset=true}}>
      {#each presetOptions as p (p.id)}
       <option value={p.id}>{presetLabel(p)}</option>
      {/each}
     </select>
     {#if selectedPresetObj && presetDesc(selectedPresetObj)}
      <small class="preset-hint">{presetDesc(selectedPresetObj)}</small>
     {/if}
     {#if isH2ValueNetActive}
      <small class="valuenet-badge" data-testid="h2-valuenet-badge">{t($locale,`✦ 已激活 ${h2PhaseLabel} 有界残差 + 轻量搜索 (${h2PhaseLabel} Residual + Search)`,`✦ Active: ${h2PhaseLabel} Residual + Search`)}</small>
     {:else if isH2MechFallback}
      <small class="mech-badge" data-testid="h2-mech-badge">{t($locale,'当前模式运行 H2-Mech + Search（纯机制评估 + 轻量搜索）','Running H2-Mech + Search (mechanistic evaluator + lightweight search)')}</small>
     {/if}
    </label>
    <div class="setting"><b>{t($locale,'对局人数','Players')}</b><div class="segments">{#each [2,3,4] as n}<button data-testid={`lobby-players-${n}`} aria-pressed={capacity===n} on:click={()=>resize(n)}>{t($locale,`${n} 人`,`${n}P`)}</button>{/each}</div></div>
    <div class="setting"><b>{t($locale,'游戏版本','Edition')}</b><div class="segments"><button data-testid="lobby-ruleset-base" aria-pressed={options.ruleset==='base'} on:click={()=>options.ruleset='base'}>{t($locale,'基础版','Base')}</button><button data-testid="lobby-ruleset-marine" aria-pressed={options.ruleset==='marine'} on:click={()=>options.ruleset='marine'}>{t($locale,'海洋世界','Marine Worlds')}</button></div></div>
    {#if options.ruleset==='marine'}<label>{t($locale,'行动卡准备','Action Cards')}<select data-testid="lobby-action-cards" bind:value={options.actionCards}><option value="draft">{t($locale,'海洋变体轮抽','Marine Variant Draft')}</option><option value="base">{t($locale,'基础五张行动卡','Base 5 Action Cards')}</option></select></label>{/if}
    <div class="setting"><b>{t($locale,'推广卡','Promo Packs')}</b><div class="segments"><button aria-pressed={options.promoPacks?.includes('arcade')??false} on:click={()=>togglePromo('arcade')}>{t($locale,'游戏厅','Arcade')}</button><button aria-pressed={options.promoPacks?.includes('dice-tower-2024')??false} on:click={()=>togglePromo('dice-tower-2024')}>{t($locale,'水豚与宣传团队','Capybara & Promo')}</button></div></div>
    <div class="setting"><b>{t($locale,'玩家互动','Interaction')}</b><div class="segments"><button data-testid="lobby-peaceful-off" aria-pressed={!options.peaceful} on:click={()=>options.peaceful=false}>{t($locale,'标准 · 含攻击','Standard')}</button><button data-testid="lobby-peaceful-on" aria-pressed={!!options.peaceful} on:click={()=>options.peaceful=true}>{t($locale,'和平模式','Peaceful')}</button></div></div>
    <label>{t($locale,'地图安排','Map Assignment')}<select bind:value={options.mapMode}><option value="chosen">{t($locale,'各席自选','Choose per Seat')}</option><option value="random">{t($locale,'随机地图池','Random Pool')}</option></select></label>
    <button class="map-toggle" aria-expanded={showMaps} on:click={()=>showMaps=!showMaps}>{showMaps?t($locale,'收起地图选择','Hide Maps'):t($locale,'选择地图','Choose Maps')} <span>{showMaps?'−':'＋'}</span></button>
    {#if showMaps}<div class="map-picker"><MatchMapPicker {catalog} {capacity} mode={options.mapMode} bind:maps={options.maps} bind:pool={options.mapPool} bind:duplicates={options.allowDuplicateMaps}/></div>{:else}<p class="map-summary">{options.mapMode==='chosen'?options.maps.slice(0,capacity).map(mapName).join(' · '):t($locale,`${options.mapPool.length} 张地图候选 · ${options.allowDuplicateMaps?'允许重复':'不重复'}`,`${options.mapPool.length} maps in pool · ${options.allowDuplicateMaps?'Duplicates OK':'Unique'}`)}</p>{/if}
    {#if !room}<label>{t($locale,'随机种子 · 可留空','Random Seed (optional)')}<input inputmode="numeric" bind:value={seed} placeholder={t($locale,'每局随机','Random each game')}/></label>{/if}
   </fieldset>
   {#if room&&!locked&&host}<button class="primary save-button" data-testid="lobby-save-btn" disabled={busy||!validPool} on:click={persist}>{t($locale,'保存对局设置','Save Match Settings')}</button>{/if}
   <div class="settings-note"><GameIcon kind="animals" size={23}/><p>{t($locale,'对局中支持中英双语实时提示、可中断复盘与悔棋，全部计算在浏览器后台 Worker 完成。','Supports bilingual live hints, cancellable post-game review, and undo — all computed locally in a Web Worker.')}</p></div>
  </aside>
 </div>
 {#if error}<p role="alert" class="feedback error">{trServer(error,$locale)}</p>{/if}{#if notice}<p role="status" class="feedback">{trServer(notice,$locale)}</p>{/if}
</section>

<style>
 .room-lobby{border:0;box-shadow:none;--ink:#29453d;--muted:#738178;--green:#276b57;max-width:1776px;margin:0 auto;padding:30px 28px 24px;color:var(--ink)}.room-lobby .lobby-heading{background:transparent;border:0;padding:0;display:flex;align-items:center;justify-content:space-between;gap:20px;margin-bottom:24px}.lobby-heading small{font-size:10px;letter-spacing:2.5px;color:var(--muted)}h1{color:var(--ink);font-size:28px;font-weight:650;letter-spacing:1px;margin:9px 0}p{font-size:12px;line-height:1.65;color:var(--muted);margin:8px 0}h2{font-size:15px;margin:0}h3{font-size:17px;margin:10px 0 0}.heading-tags{display:flex;gap:8px;align-items:center;flex-wrap:wrap}.heading-tags span,.table-status{padding:7px 12px;border-radius:20px;background:#e6ece4;font-size:11px;white-space:nowrap}.heading-tags .role-tag{background:#dbeadd;color:#276b57}.lobby-grid{display:grid;grid-template-columns:255px minmax(580px,1fr) 310px;gap:22px;align-items:start}.room-social{display:grid;gap:18px}.room-card{background:#fffdf6;border:1px solid #dce1d6;border-radius:14px;padding:21px;box-shadow:0 3px 14px #284e3410}.room-card h2{margin-bottom:12px}.room-card small{font-size:10px;letter-spacing:1.4px;color:var(--muted)}button,input,select{font:inherit;font-size:12px;box-sizing:border-box;border-radius:7px}button{min-height:36px;background:#f4f5eb;color:var(--ink);border:1px solid #d4dcce;padding:8px 12px;cursor:pointer;font-weight:600;transition:background .15s}button:hover:enabled{background:#e7eee1}button.primary{background:var(--green);border-color:var(--green);color:white}button.primary:hover:enabled{background:#205744}button:disabled{opacity:.48;cursor:default}input,select{width:100%;min-height:38px;border:1px solid #d4dccc;background:#fffef9;color:var(--ink);padding:8px 10px}label{display:grid;gap:7px;font-size:12px;font-weight:600}.preset-hint{font-weight:400;font-size:11px;line-height:1.45;letter-spacing:0;color:var(--muted)}.valuenet-badge{display:block;font-weight:600;font-size:10.5px;line-height:1.4;letter-spacing:0;padding:5px 8px;border-radius:6px;background:#e1f1e6;border:1px solid #88bd9c;color:#1b5236}.mech-badge{display:block;font-weight:500;font-size:10.5px;line-height:1.4;letter-spacing:0;padding:5px 8px;border-radius:6px;background:#f3f6ec;border:1px solid #cad7c2;color:#395b49}.identity-card{display:grid;gap:14px}.identity-card h2{margin:0}.offline-card button{width:100%;margin-top:8px}.arkos-card{display:grid;gap:8px}.arkos-card h2{margin:2px 0 0;font-size:14px}.gh-link{display:block;text-align:center;padding:8px 10px;border-radius:7px;background:var(--green);color:#fff;text-decoration:none;font-size:12px;font-weight:600}.gh-link:hover{background:#205744}.gh-link.subtle-link{background:#eef3ec;color:var(--ink);border:1px solid #cdd9c9}.gh-link.subtle-link:hover{background:#e1ebde}.footer-actions{display:flex;gap:10px;align-items:center}.setting>b{font-size:12px;font-weight:600}.table-room{overflow:hidden;border-radius:17px;border:1px solid #d5ddce;background:#f2f3e9;box-shadow:0 6px 30px #284e3410}.table-heading{display:flex;justify-content:space-between;align-items:center;padding:21px 25px;background:#fafbf4;border-bottom:1px solid #e0e4d9}.table-heading small{display:block;font-size:10px;color:var(--muted);margin-bottom:5px}.table-stage{position:relative;min-height:590px;display:flex;align-items:center;justify-content:center;padding:64px 30px;box-sizing:border-box;background:radial-gradient(ellipse at center,#e0e6d5,#f0f2e8 73%)}.table-felt{position:absolute;inset:82px 76px;display:flex;flex-direction:column;align-items:center;justify-content:center;border:9px solid #b5a77b;outline:1px solid #c3b990;border-radius:150px;background:radial-gradient(ellipse at top,#52775c,#325a44);box-shadow:inset 0 0 0 2px #71926a,inset 0 5px 40px #102e392e,0 12px 25px #1e392926;color:#f7efd6;gap:13px}.table-felt strong{font-size:23px;letter-spacing:4px;font-weight:600}.table-felt>span{font-size:11px;letter-spacing:2px}.table-felt small{font-size:10px;color:#c8d8bc;margin-top:4px}.seat-grid{position:relative;z-index:1;display:grid;grid-template-columns:repeat(2,220px);gap:clamp(125px,17vw,270px)}.seat-card{background:#fffdf5;border:1px solid #d9ddca;border-radius:12px;box-shadow:0 5px 18px #22392324;text-align:center;overflow:hidden;padding:16px 15px 0;box-sizing:border-box;min-height:259px}.seat-card.you{border-color:#559576;box-shadow:0 0 0 2px #6b9b721f,0 5px 18px #22392324}.seat-card.empty{background:#fbfcf1ed;border-style:dashed}.seat-top{display:flex;align-items:center;justify-content:space-between;font-size:10px;color:var(--muted)}.seat-top small{font-size:9px;border-radius:10px;background:#e9efdf;padding:4px 7px}.seat-avatar{display:grid;place-items:center;width:48px;height:48px;background:#e5edda;color:#436b4d;border-radius:50%;margin:17px auto 0;font-size:20px;font-weight:500;border:1px solid #cfdbbf}.bot-avatar{background:#dce8e7;color:#33746d}.seat-card p{font-size:10px;margin:6px 0 16px}.seat-actions{display:flex;justify-content:center;gap:5px;min-height:35px;align-items:center}.seat-actions button{min-height:32px;padding:6px 8px;font-size:10px}.seat-actions span{color:#84907c;font-size:10px}.seat-map{border-top:1px solid #e8eadc;margin:15px -15px 0;padding:10px;background:#f6f7ec;font-size:10px;color:#7c8a6e}.seat-grid.many{grid-template-columns:repeat(2,220px);column-gap:clamp(125px,17vw,270px);row-gap:24px}.many .third{grid-column:1 / -1;justify-self:center;width:220px}.four-seats{min-height:660px;padding:32px 30px}.four-seats .table-felt{inset:110px 76px}.many .seat-card{min-height:255px}.table-footer{display:flex;justify-content:space-between;align-items:center;gap:20px;padding:20px 25px;background:#fafbf4;border-top:1px solid #dde3d5}.table-footer b{font-size:12px}.table-footer p{margin:5px 0 0;font-size:11px}.start-button{min-width:170px;min-height:43px}.settings-heading{display:flex;align-items:center;justify-content:space-between;margin-bottom:20px}.settings-heading h2{margin:0}.settings-heading span{font-size:10px;color:var(--muted)}fieldset{border:0;padding:0;margin:0;display:grid;gap:18px;min-width:0}fieldset:disabled{opacity:.7}.setting{display:grid;gap:8px}.segments{display:flex;gap:5px}.segments button{flex:1;min-width:0;padding:8px 5px;font-size:11px}.segments button[aria-pressed=true]{background:#e1ecdc;color:#306546;border-color:#92b28a;box-shadow:inset 0 0 0 1px #bdd0b4}.map-toggle{display:flex;justify-content:space-between;background:#fafcf3;font-weight:500}.map-summary{font-size:11px;margin:-10px 0 0}.map-picker{max-height:350px;overflow:auto;margin:0 -10px;padding:0 10px}.save-button{width:100%;margin-top:20px}.settings-note{display:flex;gap:10px;align-items:flex-start;border-top:1px solid #e4e8dd;padding-top:17px;margin-top:22px}.settings-note p{font-size:11px;margin:0}.feedback{padding:12px 18px;background:#e5eee1;border-radius:8px}.feedback.error{color:#a63d35;background:#f9e9e2}
 @media(min-width:1900px){.table-stage{min-height:640px}.table-stage.four-seats{min-height:700px}.seat-grid{gap:clamp(125px,17vw,300px)}.seat-grid.many{column-gap:clamp(125px,17vw,300px);row-gap:30px}}
 @media(max-width:1400px){.lobby-grid{grid-template-columns:220px minmax(430px,1fr) 270px;gap:15px}.room-lobby{padding:24px 16px}.room-card{padding:17px}.seat-grid,.seat-grid.many{grid-template-columns:repeat(2,190px);column-gap:55px}.seat-card{padding-left:10px;padding-right:10px}.seat-map{margin-left:-10px;margin-right:-10px}.many .third{width:190px}.table-felt{inset:75px 48px}.four-seats .table-felt{inset:110px 48px}.table-felt strong{font-size:18px;letter-spacing:2px}}
 @media(max-width:1080px){.lobby-grid{grid-template-columns:minmax(430px,1fr) 270px}.room-social{grid-column:1 / -1;display:flex;flex-wrap:wrap;align-items:start}.room-social>.room-card{flex:1;min-width:220px}.heading-tags{flex-wrap:wrap;justify-content:flex-end}}
 @media(max-width:740px){.room-lobby{padding:18px 10px}.lobby-heading{align-items:start}h1{font-size:20px}.heading-tags>span{display:none}.lobby-grid{display:flex;flex-direction:column;gap:16px}.room-social,.table-room,.room-settings{width:100%;box-sizing:border-box}.room-social{display:grid;grid-template-columns:1fr}.table-stage{min-height:430px;padding:30px 10px}.seat-grid,.seat-grid.many{grid-template-columns:repeat(2,minmax(135px,180px));gap:20px}.seat-card{min-height:240px}.many .third{width:180px}.four-seats{min-height:560px}.table-felt,.four-seats .table-felt{inset:40px 35px}.table-felt strong,.table-felt>span,.table-felt small{display:none}.seat-card h3{font-size:14px}.seat-actions{flex-wrap:wrap}.seat-actions button{font-size:9px}.table-heading,.table-footer{padding:16px}.table-status{font-size:9px;padding:6px}.table-footer{gap:10px;flex-wrap:wrap}.start-button{min-width:130px;font-size:11px}.room-settings fieldset{grid-template-columns:1fr 1fr}.room-settings .map-picker{grid-column:1 / -1}}
</style>
