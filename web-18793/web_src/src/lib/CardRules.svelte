<script lang="ts">
 import {onMount} from 'svelte';
 import TableCard from './TableCard.svelte';
 import CardLegend from './CardLegend.svelte';
 import CardConditionSummary from './CardConditionSummary.svelte';
 import {cardFaceLines} from './card-face';
 import {type ReferenceCard} from './reference-types';
 import {closeCardHover} from './card-hover';
 import type {CardConditions} from './types';
 import {locale,enCommonStore,t,cardNameL,cardNumberLabelL,getEnCardRules,trServer} from './i18n';
 export let card:ReferenceCard;
 export let condition:CardConditions|undefined=undefined;
 export let setup=false;
 export let displaySlot=0;
 export let onclose:()=>void=()=>{};
 export let initialDetailed=false;
 let dialog:HTMLDialogElement;let detailed=initialDetailed;
 $: face=cardFaceLines(card,$locale);
 $: displayName=cardNameL(card,$locale);
 $: enRules=$locale==='en'?getEnCardRules(card,$enCommonStore):null;
 $: detailedRules=$locale==='en'?(enRules&&enRules.length?enRules:card.rules.map(x=>trServer(x,'en'))):card.rules;
 function dismissOutside(e:MouseEvent){if(e.target!==dialog)return;const r=dialog.getBoundingClientRect();if(e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom)onclose()}
 onMount(()=>{
  const source=document.activeElement instanceof HTMLElement?document.activeElement:null;
  closeCardHover();dialog.showModal();
  return()=>{dialog.close();if(source?.isConnected)source.focus({preventScroll:true});closeCardHover()};
 });
</script>
<dialog bind:this={dialog} class="card-rules-dialog" class:detailed-entry={initialDetailed} aria-label={t($locale,`${card.name}规则`,`Rules for ${displayName}`)} on:cancel={e=>{e.preventDefault();onclose()}} on:click={dismissOutside}>
 <header><div><small>{card.id}</small><h2>{displayName}</h2></div><button class="rules-close" aria-label={t($locale,'关闭规则','Close rules')} on:click={onclose}>{t($locale,'关闭 ×','Close ×')}</button></header>
 <div class="rules-conditions"><CardConditionSummary {condition} setup={setup&&['animal','sponsor'].includes(card.kind)}/></div>
 <div class="rules-overview">
  <div class="rules-card"><TableCard {card} expanded/></div>
  <div class="rules-brief"><h3>{t($locale,'卡面摘要','Summary')}</h3><ul class="brief-lines">{#each face as line}<li>{line.text}</li>{/each}</ul>
   <div class="rules-numbers">{#each card.numbers as n}<span>{cardNumberLabelL(n.label,$locale)}<b>{#if n.label.includes('费用')&&card.liveValues?.cost}{card.liveValues.cost.current}{:else if n.label.includes('等级')&&card.liveValues?.level}{card.liveValues.level.current}{:else}{n.value}{/if}</b></span>{/each}{#if displaySlot>0&&(card.kind==='animal'||card.kind==='sponsor')}<span>{t($locale,`展示区第${displaySlot}槽`,`Display slot ${displaySlot}`)}<b>+{displaySlot} {t($locale,'钱币','Money')}</b></span>{/if}</div>
   {#if card.requirements.length}<h3>{t($locale,'前置条件','Requirements')}</h3><ul>{#each card.requirements as line}<li>{trServer(line,$locale)}</li>{/each}</ul>{/if}
   <button class="rules-expand" aria-expanded={detailed} aria-controls="card-detailed-rules" on:click={()=>detailed=!detailed}>{detailed?t($locale,'收起详细规则','Hide detailed rules'):t($locale,'查看详细规则','Show detailed rules')} <span>{detailed?'−':'＋'}</span></button>
  </div>
 </div>
 {#if detailed}<section id="card-detailed-rules" class="rules-long"><h3>{t($locale,'效果','Effects')}</h3><ul>{#each detailedRules as line}<li>{line}</li>{/each}</ul>{#if card.timing.length}<h3>{t($locale,'结算时机','Timing')}</h3><ul>{#each card.timing as line}<li>{trServer(line,$locale)}</li>{/each}</ul>{/if}{#if card.notes.length}<h3>{t($locale,'补充规则','Notes')}</h3><ul>{#each card.notes as line}<li>{trServer(line,$locale)}</li>{/each}</ul>{/if}<CardLegend/>{#if card.sources.length}<h3>{t($locale,'规则来源','Sources')}</h3>{#each card.sources as source}<a href={source} target="_blank" rel="noreferrer">{new URL(source).hostname} ↗</a>{/each}{/if}</section>{/if}
</dialog>
<style>
 .rules-conditions{order:0;flex-shrink:0}.rules-conditions:empty{display:none}
 .detailed-entry[open]{display:flex;flex-direction:column}.detailed-entry>header{order:0;flex-shrink:0}.detailed-entry .rules-long{order:1;margin-top:0;padding-top:0;border-top:0}.detailed-entry .rules-overview{order:2;margin-top:24px;padding-top:22px;border-top:1px solid #c8c4a9;flex-shrink:0}
 .card-rules-dialog{box-sizing:border-box;width:min(740px,calc(100vw - 24px));max-height:calc(100dvh - 32px);margin:auto;padding:20px;border:1px solid #a39370;border-radius:10px;background:#faf4e5;color:#354636;box-shadow:0 16px 70px #18352755;overflow:auto;font:14px/1.65 Arial,'Microsoft YaHei',sans-serif;overscroll-behavior:contain}.card-rules-dialog::backdrop{background:#20382c88}
 header{display:flex;justify-content:space-between;align-items:flex-start;gap:12px;margin-bottom:22px}h2{font-size:23px;line-height:1.4;margin:4px 0 0}small{font-size:11px;color:#788066}h3{font-size:14px;line-height:1.5;margin:0 0 10px}ul{padding-left:20px;margin:8px 0 20px}li{margin:5px 0}.rules-overview{display:flex;align-items:flex-start;gap:24px}.rules-card{width:300px;flex:none}.rules-brief{flex:1;min-width:0}.brief-lines{font-size:16px}.rules-numbers{display:flex;flex-wrap:wrap;gap:8px;margin:18px 0}.rules-numbers span{padding:5px 8px;background:#e6ead4;border-radius:4px;font-size:12px}.rules-numbers b{margin-left:8px}.rules-close,.rules-expand{box-sizing:border-box;border:1px solid #869780;border-radius:5px;background:#e2e8d1;color:#375a49;font:13px/20px Arial,'Microsoft YaHei',sans-serif;white-space:nowrap;cursor:pointer}.rules-close{width:72px;min-width:72px;height:32px;padding:0}.rules-expand{display:flex;align-items:center;justify-content:space-between;width:100%;height:40px;padding:0 12px}.rules-long{border-top:1px solid #c8c4a9;padding-top:22px;margin-top:24px}.rules-long a{display:inline-block;margin:0 14px 8px 0;color:#306d70}.rules-long :global(.card-legend){font-size:12px}
 @media(max-width:620px){.card-rules-dialog{padding:16px}.rules-overview{flex-direction:column;align-items:center;gap:18px}.rules-card{max-width:100%}.rules-brief{width:100%}h2{font-size:20px}.rules-numbers{margin:12px 0}}
</style>
