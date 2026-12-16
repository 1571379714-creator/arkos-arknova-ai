<script lang="ts">
 import CardChoices from './CardChoices.svelte';import GameIcon from './GameIcon.svelte';import type {ReferenceCard} from './reference-types';
 export let cards:ReferenceCard[]=[];export let selected='';export let upgraded=false;export let before=true;export let moneyMode=false;export let busy=false;
 export let onselect:(id:string)=>void=()=>{};export let onchoose:(choice:string)=>void=()=>{};
</script>
<div class="sponsor-three-choice">
 <p><strong>赞助商3 {upgraded?'II':'I'} · {before?'行动前':'行动后'}</strong>　弃{upgraded?'任意一张动物园手牌':'一张赞助商手牌'}，选择收益。</p>
 <CardChoices cards={cards.filter(c=>upgraded||c.kind==='sponsor').map(card=>({card,caption:'作为弃牌',disabled:busy}))} {selected} title="赞助商3弃牌" {onselect}/>
 <div class="three-options">
  <button disabled={busy||!selected} on:click={()=>onchoose('money')}><GameIcon kind="money" size={26}/>弃牌 · 获得4钱币</button>
  {#if upgraded&&before&&!moneyMode}<button disabled={busy||!selected} on:click={()=>onchoose('discount')}><GameIcon kind="sponsors" size={26}/>弃牌 · 一张赞助商等级−2</button>{/if}
  <button disabled={busy} on:click={()=>onchoose('skip')}>{before?'保留到行动后':'跳过弃牌'}</button>
 </div>
</div>
<style>.sponsor-three-choice{flex:1 1 100%;min-width:0}.three-options{display:flex;flex-wrap:wrap;gap:6px;margin-top:8px}.three-options button{display:flex;align-items:center;justify-content:center;gap:8px;width:222px;height:42px!important;box-sizing:border-box;font-size:12px!important;white-space:nowrap}</style>
