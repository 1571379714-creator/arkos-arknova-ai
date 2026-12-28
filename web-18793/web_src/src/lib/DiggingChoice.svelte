<script lang="ts">
 import CardChoices from './CardChoices.svelte';
 import GameIcon from './GameIcon.svelte';
 import type {ReferenceCard} from './reference-types';
 import {locale,t} from './i18n';
 export let count=1;
 export let display:(ReferenceCard|null|undefined)[]=[];
 export let hand:ReferenceCard[]=[];
 export let disabled=false;
 export let onchoose:(source:'hand'|'display',id:string)=>void=()=>{};
 
 export let onskip:()=>void=()=>{};
 $: publicOptions=display.flatMap((card,i)=>card?[{card,caption:t($locale,'第 '+(i+1)+' 槽 · 弃置并补牌',`Slot ${i+1} · Discard & Refill`),disabled}]:[]);
</script>
<div class="digging-choice" aria-label={t($locale,'刨挖选择','Digging Choice')}>
 <div class="digging-heading"><GameIcon kind="cards" size={30}/><strong>{t($locale,`刨挖 · 最多还可 ${count} 次`,`Digging · ${count} left`)}</strong><button {disabled} on:click={onskip}>{t($locale,'结束刨挖','Done Digging')}</button></div>
 <p>{t($locale,'选一张展示区卡牌立即弃置并补牌，或弃一张手牌再抽一张。每次完成后可重新选择，也可直接点击下方实体卡牌。','Discard 1 display card & replenish, OR discard 1 hand card & draw 1 from deck.')}</p>
 <CardChoices cards={publicOptions} {disabled} title={t($locale,'刨挖展示区卡牌 · 不限声望','Dig Display Card')} onselect={id=>onchoose('display',id)}/>
 {#if hand.length}<CardChoices cards={hand.map(card=>({card,caption:t($locale,'弃置 · 抽 1 张','Discard · Draw 1'),disabled}))} {disabled} title={t($locale,'刨挖手牌','Dig Hand Card')} onselect={id=>onchoose('hand',id)}/>{/if}
</div>
<style>
 .digging-heading{display:flex;align-items:center;gap:9px;min-height:38px}.digging-heading strong{font-size:15px}.digging-heading button{margin-left:auto;min-width:98px;height:34px;flex-shrink:0}.digging-choice p{font-size:12px;line-height:1.5;margin:5px 0 9px;color:#526c61}
</style>
