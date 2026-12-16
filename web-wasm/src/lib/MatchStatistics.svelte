<script lang="ts">
 import {onMount} from 'svelte';import type {State} from './types';import type {ReferenceDeck} from './reference-types';import {label} from './types';
 export let state:State;export let library:ReferenceDeck|null=null;export let room='';export let token='';
 type Stats={players:{player:number;actions:Record<string,number>;decisions:number;undoCount:number;timedDecisions:number;totalMs:number;maxMs:number;medianMs:number;p90Ms:number;moneyGained:number;moneySpent:number;animalsPlayed:number;sponsorsPlayed:number}[];note:string;timingCoverage?:number};
 let stats:Stats|null=null;
 const duration=(ms:number)=>`${Math.floor(ms/60000)}分${Math.floor(ms/1000)%60}秒`;
 const kind=(id:string)=>library?.cards.find(c=>c.id===id&&(state.ruleset==='marine'?c.set==='marine':c.set==='base'))?.kind||library?.cards.find(c=>c.id===id)?.kind;
 onMount(()=>{let gone=false;if(room&&token)void fetch(`/api/rooms/${room}/statistics`,{headers:{Authorization:`Bearer ${token}`}}).then(r=>r.ok?r.json():null).then(s=>{if(!gone&&s)stats=s;}).catch(()=>{});return()=>{gone=true;};});
</script>
<section class="match-statistics"><h3>对局统计与用时</h3><p>休息轮次 {state.round} · 正式行动计数 {state.turn}。终局存量与累计发生次数分开显示。</p>
<div class="stats-scroll"><table><thead><tr><th>项目</th>{#each state.players as p}<th>{p.name}</th>{/each}</tr></thead><tbody>
{#each [
 ['自身行动数',...state.players.map(p=>p.turnsTaken??'未记录')],
 ['园内动物（终局）',...state.players.map(p=>p.played.filter(id=>kind(id)==='animal'&&!p.rescued?.includes(id)).length)],
 ['赞助商（终局）',...state.players.map(p=>p.played.filter(id=>kind(id)==='sponsor').length)],
 ['已支持保护项目',...state.players.map(p=>p.claimed.length)],
 ['已升级行动卡',...state.players.map(p=>p.actions.filter(a=>a.upgraded).length)],
 ['建筑占地',...state.players.map(p=>new Set(p.enclosures.flatMap(e=>e.cells.map(c=>`${c.q},${c.r}`))).size)],
 ['合作动物园 / 大学',...state.players.map(p=>`${p.partners.length} / ${p.universities.length}`)],
 ['声望 / 固定收入',...state.players.map(p=>`${p.reputation} / ${p.income}`)],
 ['剩余钱币 / X',...state.players.map(p=>`${p.money} / ${p.x}`)]
] as row}<tr>{#each row as value,i}{#if i===0}<th>{value}</th>{:else}<td>{value}</td>{/if}{/each}</tr>{/each}
{#if stats}{#each ['animals','build','cards','association','sponsors'] as action}<tr><th>{label(action)}行动（有效分支）</th>{#each state.players as p}<td>{stats.players.find(x=>x.player===p.id)?.actions[action]||0}</td>{/each}</tr>{/each}
{#each [['累计入园动物','animalsPlayed'],['累计打出赞助商','sponsorsPlayed'],['累计获得钱币（净增）','moneyGained'],['累计支出钱币（净减）','moneySpent'],['子操作次数','decisions'],['撤回操作次数','undoCount']] as row}<tr><th>{row[0]}</th>{#each state.players as p}<td>{(stats.players.find(x=>x.player===p.id) as any)?.[row[1]]??0}</td>{/each}</tr>{/each}
{#each [['有计时操作数','timedDecisions'],['累计操作用时','totalMs'],['中位用时','medianMs'],['90%分位用时','p90Ms'],['最长一次等待','maxMs']] as row}<tr><th>{row[0]}</th>{#each state.players as p}{@const player=stats.players.find(x=>x.player===p.id)}<td>{row[1]==='timedDecisions'?player?.timedDecisions||0:player?.timedDecisions?duration((player as any)[row[1]]):'未记录'}</td>{/each}</tr>{/each}{/if}
</tbody></table></div>
{#if stats}<p>{stats.note}</p>{:else}<p>当前服务尚未提供历史操作计时；不根据浏览器停留时长推算整局用时。计时与行动分布统计将在下次服务更新后记录。</p>{/if}
</section>
<style>.match-statistics{flex-basis:100%;width:100%;padding:10px;box-sizing:border-box}.match-statistics p{font-size:11px;line-height:1.6;color:#60705b}.stats-scroll{overflow:auto}table{border-collapse:collapse;min-width:100%;font-size:12px}th,td{padding:7px 10px;border:1px solid #c5cdb9;text-align:center;white-space:nowrap}thead{background:#dce8d3}tbody th{text-align:left;background:#f0f1e3}</style>
