<script lang="ts">
 import type {ReferenceCard} from './reference-types';
 import {effectiveAbilities} from './peaceful';
 import {abilityNames} from './terminology';
 import {cardHover} from './card-hover';
 import CardArt from './CardArt.svelte';
 import ReferenceArtwork from './ReferenceArtwork.svelte';
 import GameIcon from './GameIcon.svelte';
 import {locale,t,cardNameL,abilityNameL} from './i18n';
 export let cards:ReferenceCard[]=[];
 export let options:string[]=[];
 export let selected='';
 export let peaceful=false;
 export let disabled=false;
 export let onchoose:(key:string)=>void=()=>{};
 $: available=cards.filter(c=>options.some(key=>key.startsWith(c.id+':')));
</script>
<div class="copy-abilities" aria-label={t($locale,'共生能力选择','Symbiosis Ability Choice')}>
 {#each available as card}
  <section class:chosen={selected===card.id} use:cardHover={card}>
   <div class="copy-heading"><div class="copy-art"><ReferenceArtwork {card}><CardArt name={card.nameEn} tags={card.tags} kind={card.kind}/></ReferenceArtwork></div><strong>{cardNameL(card,$locale)}<small>{card.id}</small></strong></div>
   <div class="copy-options">{#each effectiveAbilities(card,peaceful) as ability,index}{#if options.includes(`${card.id}:${index}`)}
    <button disabled={disabled} aria-label={t($locale,`复制 ${card.id} ${abilityNames[ability.type]||ability.type}`,`Copy ${card.id} ${abilityNameL(ability.type,'en')}`)} on:click={()=>onchoose(`${card.id}:${index}`)}><GameIcon kind="animals" size={21}/><span>{abilityNameL(ability.type,$locale)}{ability.value?' '+ability.value:''}</span></button>
   {/if}{/each}</div>
  </section>
 {/each}
</div>
<style>
 .copy-abilities{display:flex;flex-wrap:wrap;gap:10px}.copy-abilities section{box-sizing:border-box;width:228px;min-height:128px;padding:8px;border:1px solid #819995;border-radius:7px;background:linear-gradient(125deg,#f7f0d6,#d9ece7);color:#355951}.copy-abilities section.chosen{outline:3px solid #d5ad48}.copy-heading{height:54px;display:flex;align-items:center;gap:9px}.copy-art{width:62px;height:48px;overflow:hidden;flex:none;border-radius:3px}.copy-art :global(svg){width:100%;height:100%}.copy-heading strong{font-size:13px;line-height:19px}.copy-heading small{display:block;font-size:10px;color:#687a6c}.copy-options{display:flex;flex-wrap:wrap;gap:6px;margin-top:6px}.copy-options button{box-sizing:border-box;display:flex;align-items:center;gap:5px;width:100%;height:34px;padding:4px 9px;border:1px solid #9aaf9d;border-radius:4px;background:#fffbeb;color:#34554a;font:600 12px/18px Arial,'Microsoft YaHei',sans-serif;cursor:pointer}.copy-options button:hover:not(:disabled){background:#e3efcd;border-color:#547b70}.copy-options button:disabled{opacity:.4;cursor:default}
</style>
