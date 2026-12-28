<script lang="ts">
 import {onMount} from 'svelte';
 import type {ArkNovaPlayerStats,Player,State} from './types';
 import type {ReferenceDeck} from './reference-types';
 import {locale,t,trServer} from './i18n';
 export let state:State;
 export let library:ReferenceDeck|null=null;
 export let room='';
 export let token='';

 type PlayerStatRow={
  player:number;
  actions:Record<string,number>;
  decisions:number;
  undoCount:number;
  timedDecisions:number;
  totalMs:number;
  maxMs:number;
  medianMs:number;
  p90Ms:number;
  moneyGained:number;
  moneySpent:number;
  animalsPlayed:number;
  sponsorsPlayed:number;
  arkNova?:ArkNovaPlayerStats;
 };
 type StatsResponse={players:PlayerStatRow[];note:string;timingCoverage?:number};
 type MetricDef={
  key:string;
  label:string;
  bgaKey:string;
  fmt?:'int'|'bool'|'float2'|'ms';
  highlight?:'high'|'low'|'none';
  fallback?:(p:Player,row?:PlayerStatRow)=>number|null;
 };
 type GroupDef={id:string;title:string;items:MetricDef[]};

 let stats:StatsResponse|null=null;
 let activeGroup='all';

 const GROUP_TITLES_EN:Record<string,string>={core:'Core & Efficiency',actions:'Actions & X-Tokens',economy:'Economy',cards:'Cards & Animals',association:'Association Tasks',zoo:'Zoo Buildings',upgrades:'Action Upgrades',icons:'Endgame Icons (16)',timing:'Timing & Decisions'};
 const metricLabel=(item:MetricDef,loc:'zh'|'en')=>loc==='en'?item.bgaKey.replaceAll('_',' '):item.label;
 const groupTitle=(g:GroupDef,loc:'zh'|'en')=>loc==='en'?(GROUP_TITLES_EN[g.id]||g.title):g.title;
 const duration=(ms:number,loc:'zh'|'en'='zh')=>loc==='en'?`${Math.floor(ms/60000)}m ${Math.floor(ms/1000)%60}s`:`${Math.floor(ms/60000)}分${Math.floor(ms/1000)%60}秒`;
 const kindOf=(id:string)=>library?.cards.find(c=>c.id===id&&(state.ruleset==='marine'?c.set==='marine':c.set==='base'))?.kind||library?.cards.find(c=>c.id===id)?.kind;
 const countActionUpgraded=(p:Player,act:string)=>p.actions.some(a=>a.kind===act&&a.upgraded)?1:0;
 const countEnclosures=(p:Player)=>p.enclosures.filter(e=>['enclosure','petting_zoo','reptile_house','large_bird_aviary','aviary','small_aquarium','large_aquarium'].includes(e.kind)).length;
 const countUnique=(p:Player)=>p.enclosures.filter(e=>['unique','tunnel'].includes(e.kind)).length;
 const iconVal=(p:Player,k:string)=>Number(p.icons?.[k]??0);

 const GROUPS:GroupDef[]=[
  {
   id:'core',
   title:'核心与效率',
   items:[
    {key:'Number_of_turns',label:'行动回合数',bgaKey:'Number_of_turns',highlight:'none',fallback:p=>p.turnsTaken??null},
    {key:'Number_of_breaks_triggered',label:'触发休息次数',bgaKey:'Number_of_breaks_triggered',highlight:'none'},
    {key:'Triggered_end_of_game',label:'触发终局',bgaKey:'Triggered_end_of_game',fmt:'bool',highlight:'none'},
    {key:'Score',label:'终局得分（100分制）',bgaKey:'Score',highlight:'high',fallback:p=>p.score},
    {key:'Appeal',label:'魅力',bgaKey:'Appeal',highlight:'high',fallback:p=>p.appeal},
    {key:'Conservation',label:'保护点数',bgaKey:'Conservation',highlight:'high',fallback:p=>p.conservation},
    {key:'Reputation',label:'声望',bgaKey:'Reputation',highlight:'high',fallback:p=>p.reputation},
    {key:'points_per_turn',label:'场均每回合得分',bgaKey:'points_per_turn',fmt:'float2',highlight:'high',fallback:p=>p.turnsTaken?Number((p.score/p.turnsTaken).toFixed(2)):null},
    {key:'points_per_money',label:'钱币转化效率（分/钱）',bgaKey:'points_per_money',fmt:'float2',highlight:'high'},
   ],
  },
  {
   id:'actions',
   title:'行动分布与 X 标记',
   items:[
    {key:'Build_actions',label:'建造行动',bgaKey:'Build_actions',highlight:'none',fallback:(_,r)=>r?.actions?.build??null},
    {key:'Animals_actions',label:'动物行动',bgaKey:'Animals_actions',highlight:'none',fallback:(_,r)=>r?.actions?.animals??null},
    {key:'Cards_actions',label:'卡牌行动',bgaKey:'Cards_actions',highlight:'none',fallback:(_,r)=>r?.actions?.cards??null},
    {key:'Association_actions',label:'协会行动',bgaKey:'Association_actions',highlight:'none',fallback:(_,r)=>r?.actions?.association??null},
    {key:'Sponsors_actions',label:'赞助商行动',bgaKey:'Sponsors_actions',highlight:'none',fallback:(_,r)=>r?.actions?.sponsors??null},
    {key:'determinations',label:'果断额外行动',bgaKey:'determinations',highlight:'high'},
    {key:'X_Tokens_gained',label:'累计获得 X 标记',bgaKey:'X_Tokens_gained',highlight:'high'},
    {key:'X_Tokens_gained_instead_of_action',label:'改取 X 行动次数',bgaKey:'X_Tokens_gained_instead_of_action',highlight:'none'},
    {key:'X_Tokens_used',label:'累计消耗 X 标记',bgaKey:'X_Tokens_used',highlight:'high'},
   ],
  },
  {
   id:'economy',
   title:'经济流水',
   items:[
    {key:'Money_gained',label:'累计获得钱币',bgaKey:'Money_gained',highlight:'high',fallback:(_,r)=>r?.moneyGained??null},
    {key:'Money_gained_through_income',label:'休息收入获得钱币',bgaKey:'Money_gained_through_income',highlight:'high'},
    {key:'Money_spent_on_animals',label:'动物花费钱币',bgaKey:'Money_spent_on_animals',highlight:'none'},
    {key:'Money_spent_on_enclosures',label:'建造花费钱币',bgaKey:'Money_spent_on_enclosures',highlight:'none'},
    {key:'Money_spent_on_donations',label:'捐赠花费钱币',bgaKey:'Money_spent_on_donations',highlight:'none'},
    {key:'Money_spent_for_playing_cards_from_reputation_range',label:'声望范围打牌槽位费',bgaKey:'Money_spent_for_playing_cards_from_reputation_range',highlight:'none'},
   ],
  },
  {
   id:'cards',
   title:'手牌与打出',
   items:[
    {key:'Cards_drawn_from_deck',label:'牌库摸牌数',bgaKey:'Cards_drawn_from_deck',highlight:'high'},
    {key:'Cards_taken_from_reputation_range',label:'声望范围展示区取牌',bgaKey:'Cards_taken_from_reputation_range',highlight:'high'},
    {key:'Snapped_cards',label:'精选（Snap）卡牌',bgaKey:'Snapped_cards',highlight:'high'},
    {key:'Discarded_cards',label:'弃牌数',bgaKey:'Discarded_cards',highlight:'none'},
    {key:'Played_animals',label:'累计打出动物',bgaKey:'Played_animals',highlight:'high',fallback:(p,r)=>r?.animalsPlayed??p.played.filter(id=>kindOf(id)==='animal').length},
    {key:'Played_sponsors',label:'累计打出赞助商',bgaKey:'Played_sponsors',highlight:'high',fallback:(p,r)=>r?.sponsorsPlayed??p.played.filter(id=>kindOf(id)==='sponsor').length},
    {key:'Released_animals',label:'放归动物数',bgaKey:'Released_animals',highlight:'high'},
   ],
  },
  {
   id:'association',
   title:'协会任务',
   items:[
    {key:'Association_workers',label:'终局协会事务员',bgaKey:'Association_workers',highlight:'high',fallback:p=>p.workers},
    {key:'Donation_association_tasks',label:'捐赠任务',bgaKey:'Donation_association_tasks',highlight:'high'},
    {key:'Reputation_association_tasks',label:'声望任务',bgaKey:'Reputation_association_tasks',highlight:'high'},
    {key:'Partner_zoo_association_tasks',label:'合作动物园任务',bgaKey:'Partner_zoo_association_tasks',highlight:'high',fallback:p=>p.partners.length},
    {key:'University_association_tasks',label:'大学任务',bgaKey:'University_association_tasks',highlight:'high',fallback:p=>p.universities.length},
    {key:'Conservation_project_association_tasks',label:'保护项目任务',bgaKey:'Conservation_project_association_tasks',highlight:'high',fallback:p=>p.claimed.length},
   ],
  },
  {
   id:'zoo',
   title:'动物园建造',
   items:[
    {key:'Built_enclosures',label:'建造饲养区（含特馆）',bgaKey:'Built_enclosures',highlight:'high',fallback:countEnclosures},
    {key:'Built_kiosks',label:'建造贩售亭',bgaKey:'Built_kiosks',highlight:'high',fallback:p=>p.enclosures.filter(e=>e.kind==='kiosk').length},
    {key:'Built_pavilions',label:'建造休憩亭',bgaKey:'Built_pavilions',highlight:'high',fallback:p=>p.enclosures.filter(e=>e.kind==='pavilion').length},
    {key:'Built_unique_buildings',label:'建造独有建筑',bgaKey:'Built_unique_buildings',highlight:'high',fallback:countUnique},
    {key:'Covered_hexes',label:'已覆盖地块',bgaKey:'Covered_hexes',highlight:'high',fallback:p=>new Set(p.enclosures.flatMap(e=>e.cells.map(c=>`${c.q},${c.r}`))).size},
    {key:'Empty_hexes',label:'剩余空地块',bgaKey:'Empty_hexes',highlight:'low'},
   ],
  },
  {
   id:'upgrades',
   title:'行动卡升级',
   items:[
    {key:'Upgraded_action_cards',label:'已升级行动卡数',bgaKey:'Upgraded_action_cards',highlight:'high',fallback:p=>p.actions.filter(a=>a.upgraded).length},
    {key:'Upgraded_Animals_action_card',label:'升级「动物」',bgaKey:'Upgraded_Animals_action_card',fmt:'bool',highlight:'none',fallback:p=>countActionUpgraded(p,'animals')},
    {key:'Upgraded_Build_action_card',label:'升级「建造」',bgaKey:'Upgraded_Build_action_card',fmt:'bool',highlight:'none',fallback:p=>countActionUpgraded(p,'build')},
    {key:'Upgraded_Cards_action_card',label:'升级「卡牌」',bgaKey:'Upgraded_Cards_action_card',fmt:'bool',highlight:'none',fallback:p=>countActionUpgraded(p,'cards')},
    {key:'Upgraded_Sponsors_action_card',label:'升级「赞助商」',bgaKey:'Upgraded_Sponsors_action_card',fmt:'bool',highlight:'none',fallback:p=>countActionUpgraded(p,'sponsors')},
    {key:'Upgraded_Association_action_card',label:'升级「协会」',bgaKey:'Upgraded_Association_action_card',fmt:'bool',highlight:'none',fallback:p=>countActionUpgraded(p,'association')},
   ],
  },
  {
   id:'icons',
   title:'终局图标（16项）',
   items:[
    {key:'Africa_icons',label:'非洲图标',bgaKey:'Africa_icons',highlight:'high',fallback:p=>iconVal(p,'africa')},
    {key:'Europe_icons',label:'欧洲图标',bgaKey:'Europe_icons',highlight:'high',fallback:p=>iconVal(p,'europe')},
    {key:'Asia_icons',label:'亚洲图标',bgaKey:'Asia_icons',highlight:'high',fallback:p=>iconVal(p,'asia')},
    {key:'Australia_icons',label:'澳洲图标',bgaKey:'Australia_icons',highlight:'high',fallback:p=>iconVal(p,'australia')},
    {key:'Americas_icons',label:'美洲图标',bgaKey:'Americas_icons',highlight:'high',fallback:p=>iconVal(p,'americas')},
    {key:'Bird_icons',label:'鸟类图标',bgaKey:'Bird_icons',highlight:'high',fallback:p=>iconVal(p,'bird')},
    {key:'Predator_icons',label:'食肉类图标',bgaKey:'Predator_icons',highlight:'high',fallback:p=>iconVal(p,'predator')},
    {key:'Herbivore_icons',label:'食草类图标',bgaKey:'Herbivore_icons',highlight:'high',fallback:p=>iconVal(p,'herbivore')},
    {key:'Bear_icons',label:'熊类图标',bgaKey:'Bear_icons',highlight:'high',fallback:p=>iconVal(p,'bear')},
    {key:'Reptile_icons',label:'爬行类图标',bgaKey:'Reptile_icons',highlight:'high',fallback:p=>iconVal(p,'reptile')},
    {key:'Primate_icons',label:'灵长类图标',bgaKey:'Primate_icons',highlight:'high',fallback:p=>iconVal(p,'primate')},
    {key:'Petting_Zoo_icons',label:'萌宠图标',bgaKey:'Petting_Zoo_icons',highlight:'high',fallback:p=>iconVal(p,'pet')},
    {key:'Sea_Animal_icons',label:'海洋类图标',bgaKey:'Sea_Animal_icons',highlight:'high',fallback:p=>iconVal(p,'sea_animal')},
    {key:'Water_icons',label:'水域图标',bgaKey:'Water_icons',highlight:'high',fallback:p=>iconVal(p,'water')},
    {key:'Rock_icons',label:'岩石图标',bgaKey:'Rock_icons',highlight:'high',fallback:p=>iconVal(p,'rock')},
    {key:'Science_icons',label:'科研图标',bgaKey:'Science_icons',highlight:'high',fallback:p=>iconVal(p,'science')},
   ],
  },
  {
   id:'timing',
   title:'计时与操作',
   items:[
    {key:'_decisions',label:'子操作次数',bgaKey:'decisions',highlight:'none',fallback:(_,r)=>r?.decisions??null},
    {key:'_undoCount',label:'撤回操作次数',bgaKey:'undoCount',highlight:'none',fallback:(_,r)=>r?.undoCount??null},
    {key:'_timedDecisions',label:'有计时操作数',bgaKey:'timedDecisions',highlight:'none',fallback:(_,r)=>r?.timedDecisions??null},
    {key:'_totalMs',label:'累计操作用时',bgaKey:'totalMs',fmt:'ms',highlight:'none',fallback:(_,r)=>r?.timedDecisions?r.totalMs:null},
    {key:'_medianMs',label:'中位用时',bgaKey:'medianMs',fmt:'ms',highlight:'none',fallback:(_,r)=>r?.timedDecisions?r.medianMs:null},
    {key:'_p90Ms',label:'90%分位用时',bgaKey:'p90Ms',fmt:'ms',highlight:'none',fallback:(_,r)=>r?.timedDecisions?r.p90Ms:null},
    {key:'_maxMs',label:'最长一次等待',bgaKey:'maxMs',fmt:'ms',highlight:'none',fallback:(_,r)=>r?.timedDecisions?r.maxMs:null},
   ],
  },
 ];

 const rawValue=(st:StatsResponse|null,item:MetricDef,p:Player):number|null=>{
  const row=st?.players.find(x=>x.player===p.id);
  const ark=row?.arkNova as Record<string,number>|undefined;
  if(ark&&!item.key.startsWith('_')&&typeof ark[item.key]==='number')return ark[item.key];
  if(item.fallback)return item.fallback(p,row);
  return null;
 };

 const bestValue=(st:StatsResponse|null,item:MetricDef,players:Player[]):number|null=>{
  if(players.length<2||!item.highlight||item.highlight==='none')return null;
  const nums=players.map(p=>rawValue(st,item,p)).filter((v):v is number=>v!==null&&Number.isFinite(v));
  if(nums.length<2)return null;
  const target=item.highlight==='low'?Math.min(...nums):Math.max(...nums);
  const other=item.highlight==='low'?Math.max(...nums):Math.min(...nums);
  if(target===other)return null;
  if(item.highlight==='high'&&target<=0)return null;
  return target;
 };

 const formatCell=(item:MetricDef,val:number|null,loc:'zh'|'en'='zh'):string=>{
  if(val===null||!Number.isFinite(val))return '—';
  if(item.fmt==='bool')return val>0?'✓':'—';
  if(item.fmt==='float2')return val.toFixed(2);
  if(item.fmt==='ms')return duration(val,loc);
  return String(Math.round(val));
 };

 $: visibleGroups=activeGroup==='all'?GROUPS:GROUPS.filter(g=>g.id===activeGroup);
 $: totalBreaks=stats?.players?.some(p=>p.arkNova)?stats.players.reduce((acc,p)=>acc+(p.arkNova?.Number_of_breaks_triggered||0),0):null;

 let mounted=false;
 let loadedKey='';
 let fetchSeq=0;
 function loadStats(r:string,t:string){
  const key=`${r}:${t}`;
  if(!r||!t||key===loadedKey)return;
  loadedKey=key;
  const mySeq=++fetchSeq;
  stats=null;
  void fetch(`/api/rooms/${r}/statistics`,{headers:{Authorization:`Bearer ${t}`}})
   .then(res=>res.ok?res.json():null)
   .then(s=>{if(mounted&&mySeq===fetchSeq&&s)stats=s;})
   .catch(()=>{});
 }
 $: if(mounted&&room&&token)loadStats(room,token);
 onMount(()=>{
  mounted=true;
  if(room&&token)loadStats(room,token);
  return()=>{mounted=false;};
 });
</script>

<section class="match-statistics">
 <div class="stats-header">
  <h3>{t($locale,'终局数据统计（Ark Nova Stat 标准）','Match Statistics (Ark Nova Standard)')}</h3>
  <span class="stats-meta">{totalBreaks!==null?t($locale,`累计休息 ${totalBreaks} 次`,`${totalBreaks} Breaks`):t($locale,`休息轮次 ${state.round}`,`Round ${state.round}`)} · {t($locale,`总正式行动 ${state.turn}`,`${state.turn} Turns`)} · {t($locale,`${state.players.length}人局`,`${state.players.length}P`)}</span>
 </div>
 <div class="stats-tabs" role="tablist" aria-label={t($locale,'统计分类筛选','Statistics Categories')}>
  <button type="button" role="tab" aria-selected={activeGroup==='all'} class:active={activeGroup==='all'} on:click={()=>activeGroup='all'}>{t($locale,'全部统计','All Stats')}</button>
  {#each GROUPS as g (g.id)}
   <button type="button" role="tab" aria-selected={activeGroup===g.id} class:active={activeGroup===g.id} on:click={()=>activeGroup=g.id}>{groupTitle(g,$locale)}</button>
  {/each}
 </div>
 <div class="stats-scroll">
  <table>
   <thead>
    <tr>
     <th class="sticky-col">{t($locale,'统计项','Metric')}</th>
     {#each state.players as p (p.id)}
      <th>{p.name}<small>{t($locale,`（${p.score}分）`,` (${p.score})`)}</small></th>
     {/each}
    </tr>
   </thead>
   <tbody>
    {#each visibleGroups as g (g.id)}
     <tr class="group-row">
      <th colspan={state.players.length+1}>{groupTitle(g,$locale)}</th>
     </tr>
     {#each g.items as item (item.key)}
      {@const best=bestValue(stats,item,state.players)}
      <tr>
       <th class="sticky-col" title={item.bgaKey}>{metricLabel(item,$locale)}</th>
       {#each state.players as p (p.id)}
        {@const val=rawValue(stats,item,p)}
        <td class:is-best={best!==null&&val===best} class:is-bool-yes={item.fmt==='bool'&&val!==null&&val>0}>{formatCell(item,val,$locale)}</td>
       {/each}
      </tr>
     {/each}
    {/each}
   </tbody>
  </table>
 </div>
 {#if stats}
  <p class="stats-note">{trServer(stats.note,$locale)}</p>
 {:else}
  <p class="stats-note">{t($locale,'正在加载完整 Ark Nova Stat 有效分支流水统计…','Loading full Ark Nova match statistics…')}</p>
 {/if}
</section>

<style>
 .match-statistics{flex-basis:100%;width:100%;padding:10px;box-sizing:border-box}
 .stats-header{display:flex;flex-wrap:wrap;align-items:baseline;justify-content:space-between;gap:8px;margin-bottom:8px}
 .stats-header h3{margin:0;font-size:14px;color:#244337}
 .stats-meta{font-size:11px;color:#5e705c}
 .stats-tabs{display:flex;flex-wrap:wrap;gap:5px;margin-bottom:8px}
 .stats-tabs button{padding:3px 9px;font-size:11px;border-radius:999px;border:1px solid #b5c3ab;background:#f4f7ec;color:#355143;cursor:pointer;line-height:1.4}
 .stats-tabs button:hover{background:#e7efe0}
 .stats-tabs button.active{background:#2d5d4b;border-color:#2d5d4b;color:#fff;font-weight:600}
 .stats-scroll{overflow-x:auto;border:1px solid #c5cdb9;border-radius:6px;background:#fffef8}
 table{border-collapse:collapse;min-width:100%;font-size:12px;font-variant-numeric:tabular-nums}
 th,td{padding:6px 10px;border:1px solid #d5dccb;text-align:center;white-space:nowrap}
 thead th{background:#dce8d3;color:#213d31;font-weight:700}
 thead th small{font-weight:400;color:#4f685a;font-size:11px}
 tbody th.sticky-col{text-align:left;background:#f3f4e8;color:#2d4035;font-weight:500;position:sticky;left:0;z-index:1}
 thead th.sticky-col{text-align:left;position:sticky;left:0;z-index:2}
 tr.group-row th{text-align:left;background:#e6eee0;color:#234638;font-size:11px;font-weight:700;letter-spacing:.03em;padding:5px 10px}
 td.is-best{background:#e7f4ea;color:#1b5c3e;font-weight:700}
 td.is-bool-yes{color:#1f6f4a;font-weight:700}
 .stats-note{margin:8px 0 0;font-size:11px;line-height:1.6;color:#60705b}
 @media(max-width:640px){
  .match-statistics{padding:6px 2px}
  th,td{padding:5px 7px;font-size:11px}
 }
</style>
