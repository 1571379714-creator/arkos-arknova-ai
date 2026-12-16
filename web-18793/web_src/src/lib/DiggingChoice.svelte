<script lang="ts">
 import CardChoices from './CardChoices.svelte';
 import GameIcon from './GameIcon.svelte';
 import type {ReferenceCard} from './reference-types';
 export let count=1;
 export let display:(ReferenceCard|null|undefined)[]=[];
 export let hand:ReferenceCard[]=[];
 export let disabled=false;
 export let onchoose:(source:'hand'|'display',id:string)=>void=()=>{};
 
 export let onskip:()=>void=()=>{};
 $: publicOptions=display.flatMap((card,i)=>card?[{card,caption:'第 '+(i+1)+' 槽 · 弃置并补牌',disabled}]:[]);
</script>
<div class="digging-choice" aria-label="刨挖选择">
 <div class="digging-heading"><GameIcon kind="cards" size={30}/><strong>刨挖 · 最多还可 {count} 次</strong><button {disabled} on:click={onskip}>结束刨挖</button></div>
 <p>选一张展示区卡牌立即弃置并补牌，或弃一张手牌再抽一张。每次完成后可重新选择，也可直接点击下方实体卡牌。</p>
 <CardChoices cards={publicOptions} {disabled} title="刨挖展示区卡牌 · 不限声望" onselect={id=>onchoose('display',id)}/>
 {#if hand.length}<CardChoices cards={hand.map(card=>({card,caption:'弃置 · 抽 1 张',disabled}))} {disabled} title="刨挖手牌" onselect={id=>onchoose('hand',id)}/>{/if}
</div>
<style>
 .digging-heading{display:flex;align-items:center;gap:9px;min-height:38px}.digging-heading strong{font-size:15px}.digging-heading button{margin-left:auto;min-width:98px;height:34px;flex-shrink:0}.digging-choice p{font-size:12px;line-height:1.5;margin:5px 0 9px;color:#526c61}
</style>
