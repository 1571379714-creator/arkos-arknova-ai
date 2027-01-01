<script lang="ts">
 import TableCard from './TableCard.svelte';
 import type {ReferenceCard} from './reference-types';
 import {locale,t,cardNameL} from './i18n';
 export let cards:ReferenceCard[]=[];
 export let busy=false;
 export let onconfirm:(id:string)=>void=()=>{};
 export let oninspect:(card:ReferenceCard)=>void=()=>{};
 let selected='';
 $: if(!cards.some(c=>c.id===selected))selected='';
</script>
<div class="reveal-backdrop"></div>
<div class="reveal-dialog" role="dialog" aria-modal="true" aria-label={t($locale,'食腐 · 查看并选择卡牌','Scavenging · Choose 1 Card')} tabindex="-1">
 <header><div><h2>{t($locale,'食腐','Scavenging')}</h2><p>{t($locale,'查看这些牌，选择 1 张加入手牌。其余放回弃牌堆；只有你能看到这些牌。','Choose 1 card to add to hand; the rest return to the discard pile.')}</p></div><span>{t($locale,`${cards.length} 张候选`,`${cards.length} cards`)}</span></header>
 <div class="revealed-cards">{#each cards as card (card.id)}<div class="revealed-card"><TableCard motionKey={'card:'+card.id} motionOrigin="table:discard" {card} selected={selected===card.id} actionable={!busy} actionLabel={t($locale,'选择食腐卡牌 ','Pick ')+card.id+' '+cardNameL(card,$locale)} onselect={()=>{if(!busy)selected=selected===card.id?'':card.id}}/><button class="rules" on:click={()=>oninspect(card)}>{t($locale,'查看规则','Rules')}</button></div>{/each}</div>
 <footer><span>{selected?t($locale,'已选：','Selected: ')+cardNameL(cards.find(c=>c.id===selected),$locale):t($locale,'请选择要保留的牌','Choose 1 card to keep')}</span><button class="confirm" disabled={busy||!selected} on:click={()=>onconfirm(selected)}>{t($locale,'确认保留','Confirm Keep')}</button></footer>
</div>
<style>
 .reveal-backdrop{position:fixed;inset:0;background:#172d294d;z-index:70;backdrop-filter:blur(2px)}
 .reveal-dialog{position:fixed;z-index:71;left:50%;top:50%;transform:translate(-50%,-50%);box-sizing:border-box;width:max-content;max-width:calc(100vw - 60px);max-height:calc(100vh - 70px);overflow:auto;border:1px solid #b8b99b;border-radius:12px;padding:22px;background:#f8f3df;box-shadow:0 16px 60px #15251d66;color:#355447;font:14px/1.5 Arial,'Microsoft YaHei',sans-serif}
 header,footer{display:flex;align-items:center;justify-content:space-between;gap:24px}h2{margin:0;font-size:22px}p{margin:6px 0}header>span{white-space:nowrap;font-size:12px;color:#70806c}.revealed-cards{display:flex;gap:18px;padding:24px 8px 16px;overflow-x:auto;align-items:flex-start}.revealed-card{flex:none;width:180px;display:flex;flex-direction:column;align-items:stretch;gap:7px}.revealed-card :global(.table-card){--card-width:180px;--card-height:auto;width:180px;min-width:180px;max-width:180px;height:auto;min-height:0;max-height:none;aspect-ratio:375 / 522;flex:0 0 auto}.revealed-card :global(.table-card:not(.reference-style):not(.full-image-style)){grid-template-rows:100px 25px minmax(0,1fr) 24px}.revealed-card :global(.table-card:not(.reference-style):not(.full-image-style) .paper-picture){height:100px}.revealed-card :global(.table-card:not(.reference-style):not(.full-image-style) .paper-name){height:25px;line-height:25px}.revealed-card :global(.table-card:not(.reference-style):not(.full-image-style) .face-line){font-size:13px;line-height:19px}.rules{height:28px;border:0;border-radius:4px;background:#e8e9d7;color:#45634f;cursor:pointer}footer{border-top:1px solid #cbd0b9;padding-top:14px;min-height:38px}.confirm{height:36px;min-width:130px;border:1px solid #376f60;border-radius:6px;background:#487f6f;color:#fff;font:14px Arial,'Microsoft YaHei',sans-serif;cursor:pointer}.confirm:disabled{opacity:.4;cursor:default}
</style>
