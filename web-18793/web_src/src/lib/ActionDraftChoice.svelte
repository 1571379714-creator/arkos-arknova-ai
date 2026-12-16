<script lang="ts">
 import ActionFace from './ActionFace.svelte';import {cardHover} from './card-hover';import {label} from './types';
 import type {ReferenceDeck} from './reference-types';import type {ActionDraftView,Player} from './types';
 export let draft:ActionDraftView;export let players:Player[]=[];export let you=0;export let library:ReferenceDeck|null=null;export let disabled=false;
 export let onchoose:(c:Record<string,unknown>)=>void=()=>{};
 let picks:string[]=[];let key='';let upgraded=false;
 const category=(id:string)=>id.split('_')[0];
 $: final=draft.stage==='final';
 $: candidates=final?[...new Set([...draft.kept,...draft.packet,...draft.required])]:draft.packet;
 $: needed=final?2:1;
 $: currentKey=JSON.stringify([you,draft.stage,draft.round,candidates,draft.required]);
 $: if(key!==currentKey){key=currentKey;picks=[...draft.required];}
 $: submitted=!!draft.submitted[you];
 $: valid=picks.length===needed&&(!final||new Set(picks.map(category)).size===2)&&draft.required.every(id=>picks.includes(id));
 function pick(id:string){
  if(disabled||submitted||draft.required.includes(id))return;
  if(picks.includes(id)){picks=picks.filter(x=>x!==id);return;}
  let next=final?picks.filter(x=>category(x)!==category(id)):[];
  if(draft.required.some(x=>category(x)===category(id)&&x!==id))return;
  while(next.length>=needed){const removable=next.findIndex(x=>!draft.required.includes(x));if(removable<0)return;next.splice(removable,1);}
  picks=[...next,id];
 }
</script>
<section class="action-draft" aria-label="海洋行动卡轮抽">
 <header><div><h2>{final?'确定两张替代行动卡':`行动卡轮抽 · 第 ${draft.round} 轮`}</h2><p>{final?'保留两个不同类别；替换对应基础行动卡，动物放在第1槽，其余随机排列。':'选择1张保留。所有人确认后，其余牌同时传给左侧玩家。'}</p></div><button class="face-toggle" aria-pressed={upgraded} on:click={()=>upgraded=!upgraded}>{upgraded?'正在查看 II 面':'正在查看 I 面'} · 切换</button></header>
 <div class="draft-status">{#each players as player,i}<span class:ready={draft.submitted[i]}>{player.name} · {draft.submitted[i]?'已确认':'选择中'}</span>{/each}</div>
 {#if draft.required.length}<p class="required-note">三张同类时补发异类牌；补发牌必须保留，已为你选中。</p>{/if}
 <div class="draft-cards">{#each candidates as id}{@const card=library?.actions.find(c=>c.id===id)}{#if card}<button class="draft-card" class:chosen={picks.includes(id)} disabled={disabled||submitted} aria-pressed={picks.includes(id)} aria-label={'轮抽选择 · '+label(category(id))+id.split('_')[1]} use:cardHover={card} on:click={()=>pick(id)}><ActionFace {card} {upgraded}/><span class="selection-badge">{draft.required.includes(id)?'必须保留':picks.includes(id)?'已选中':'点击选择'}</span></button>{/if}{/each}</div>
 {#if !final&&draft.kept.length}<div class="draft-kept"><strong>已保留</strong>{#each draft.kept as id}{@const card=library?.actions.find(c=>c.id===id)}<span use:cardHover={card||null}>{label(category(id))}{id.split('_')[1]}</span>{/each}</div>{/if}
 <footer>{#if submitted}<b>已提交，等待其他玩家。</b>{:else}<button class="confirm" disabled={disabled||!valid} on:click={()=>onchoose({kind:'actionDraft',cards:picks})}>{final?'确认保留两张行动卡':'保留所选，传递其余'}</button><span>已选 {picks.length} / {needed} · 提交前可更换，提交后不可撤回。</span>{/if}</footer>
</section>
<style>
 .action-draft{padding:10px;color:#355449;width:100%;max-width:100%;box-sizing:border-box}.action-draft header{display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:10px 18px}.action-draft h2{font-size:20px;margin:0 0 6px}.action-draft p{font-size:13px;line-height:1.6;margin:0}.action-draft button{font:inherit;cursor:pointer}.action-draft button:disabled{cursor:default}.face-toggle{height:38px;min-width:0;max-width:100%;padding:5px 12px;border:1px solid #75938b;border-radius:4px;background:#e1ece2;color:#355449;font-size:12px!important}.draft-status{display:flex;flex-wrap:wrap;gap:8px;margin:10px 0}.draft-status span{padding:5px 12px;background:#e9e4cd;border-radius:4px;font-size:12px;min-width:0;flex:0 1 auto;box-sizing:border-box}.draft-status span.ready{background:#c7debc}.draft-cards{display:flex;gap:12px;flex-wrap:wrap;justify-content:center;padding:8px 2px}.draft-card{position:relative;width:204px;min-width:160px;height:auto;padding:0;border:0;border-radius:5px;background:#e2e7cb;text-align:left;box-shadow:0 2px 6px #3d42252b}.draft-card :global(.action-face){width:100%;height:auto}.draft-card.chosen{outline:3px solid #be902b;outline-offset:2px}.draft-card:hover:not(:disabled){box-shadow:0 3px 10px #3d422550}.draft-card:disabled{opacity:.75}.selection-badge{display:block;height:31px;line-height:31px;text-align:center;font-size:13px}.chosen .selection-badge{background:#e8cc81;color:#394a32;font-weight:bold}.draft-kept{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin:12px 0;font-size:13px}.draft-kept span{padding:5px 10px;border:1px solid #829b87;border-radius:4px;background:#dce8d7}.required-note{color:#8c6126}footer{display:flex;flex-wrap:wrap;gap:10px 14px;align-items:center;justify-content:center;margin-top:12px;min-height:42px;font-size:12px}.confirm{height:auto;min-height:40px;min-width:0;max-width:100%;padding:8px 16px;background:#397b7c;color:white;border:1px solid #2e6667;border-radius:4px}.confirm:disabled{opacity:.45}
 @media(max-width:960px){.action-draft{padding:4px}.action-draft h2{font-size:17px}.action-draft p{font-size:12px}.draft-card{width:172px;min-width:140px}}
 @media(max-width:540px){.draft-cards{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:8px;width:100%}.draft-card{width:100%;min-width:0}.confirm{width:100%}}
 @media(max-height:540px){.draft-card{width:148px;min-width:136px}.selection-badge{height:26px;line-height:26px;font-size:12px}}
</style>
