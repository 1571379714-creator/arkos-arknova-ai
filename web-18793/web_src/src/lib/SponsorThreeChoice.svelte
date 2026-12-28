<script lang="ts">
 import CardChoices from './CardChoices.svelte';import GameIcon from './GameIcon.svelte';import type {ReferenceCard} from './reference-types';
 import {locale,t} from './i18n';
 export let cards:ReferenceCard[]=[];export let selected='';export let upgraded=false;export let before=true;export let moneyMode=false;export let busy=false;
 export let onselect:(id:string)=>void=()=>{};export let onchoose:(choice:string)=>void=()=>{};
</script>
<div class="sponsor-three-choice">
 <p><strong>{t($locale,`赞助商3 ${upgraded?'II':'I'} · ${before?'行动前':'行动后'}`,`Sponsors 3 ${upgraded?'II':'I'} · ${before?'Before':'After'} Action`)}</strong>　{t($locale,`弃${upgraded?'任意一张动物园手牌':'一张赞助商手牌'}，选择收益。`,`Discard ${upgraded?'any 1 zoo card':'1 Sponsor card'} for a bonus.`)}</p>
 <CardChoices cards={cards.filter(c=>upgraded||c.kind==='sponsor').map(card=>({card,caption:t($locale,'作为弃牌','Discard'),disabled:busy}))} {selected} title={t($locale,'赞助商3弃牌','Sponsors 3 Discard')} {onselect}/>
 <div class="three-options">
  <button disabled={busy||!selected} on:click={()=>onchoose('money')}><GameIcon kind="money" size={26}/>{t($locale,'弃牌 · 获得4钱币','Discard · Gain 4 Money')}</button>
  {#if upgraded&&before&&!moneyMode}<button disabled={busy||!selected} on:click={()=>onchoose('discount')}><GameIcon kind="sponsors" size={26}/>{t($locale,'弃牌 · 一张赞助商等级−2','Discard · Sponsor Level -2')}</button>{/if}
  <button disabled={busy} on:click={()=>onchoose('skip')}>{before?t($locale,'保留到行动后','Defer to After Action'):t($locale,'跳过弃牌','Skip')}</button>
 </div>
</div>
<style>.sponsor-three-choice{flex:1 1 100%;min-width:0}.three-options{display:flex;flex-wrap:wrap;gap:6px;margin-top:8px}.three-options button{display:flex;align-items:center;justify-content:center;gap:8px;width:222px;height:42px!important;box-sizing:border-box;font-size:12px!important;white-space:nowrap}</style>
