<script lang="ts">
 import {kindNames} from './reference-types';import CardArt from './CardArt.svelte';import ReferenceArtwork from './ReferenceArtwork.svelte';import TableCard from './TableCard.svelte';import type {ReferenceCard} from './reference-types';
 import {cardHover} from './card-hover';
 import {locale,t,cardNameL,kindNameL,trServer} from './i18n';
 export let emptyMessage='';export let cards:{card:ReferenceCard;caption?:string;disabled?:boolean}[]=[];export let selected:string|string[]='';export let disabled=false;export let fullCard=false;export let title='';export let onselect:(id:string)=>void=()=>{};
 $: isSelected=(id:string)=>Array.isArray(selected)?selected.includes(id):selected===id;
 $: resolvedEmpty=emptyMessage?trServer(emptyMessage,$locale):t($locale,'没有此类手牌；可查看允许选择的展示区卡牌。','No matching hand cards; check eligible display cards.');
 $: resolvedTitle=title?trServer(title,$locale):t($locale,'选择卡牌','Choose Card');
</script>
<div class="card-choices" class:full-cards={fullCard} aria-label={resolvedTitle}>
 {#each cards as item}
  {#if fullCard}
   <div class="card-choice-full" class:chosen={isSelected(item.card.id)}>
    <TableCard card={item.card} selected={isSelected(item.card.id)} disabled={disabled||item.disabled} actionable={true} actionLabel={t($locale,`选择${kindNames[item.card.kind]||'卡牌'} ${item.card.id} ${item.card.name}`,`Select ${kindNameL(item.card.kind,'en')} ${item.card.id} ${cardNameL(item.card,'en')}`)} onselect={()=>onselect(item.card.id)}/>
    {#if item.caption}<small class="full-choice-caption">{trServer(item.caption,$locale)}</small>{/if}
   </div>
  {:else}
   <div class="card-choice-wrap" use:cardHover={item.card}><button class="card-choice" class:chosen={isSelected(item.card.id)} disabled={disabled||item.disabled} aria-label={t($locale,`选择${kindNames[item.card.kind]||'卡牌'} ${item.card.id} ${item.card.name}`,`Select ${kindNameL(item.card.kind,'en')} ${item.card.id} ${cardNameL(item.card,'en')}`)} aria-pressed={isSelected(item.card.id)} on:click={()=>onselect(item.card.id)}><span class="choice-art"><ReferenceArtwork card={item.card}><CardArt name={item.card.nameEn} tags={item.card.tags} kind={item.card.kind}/></ReferenceArtwork></span><span class="choice-name"><b>{cardNameL(item.card,$locale)}</b><small>{item.caption?trServer(item.caption,$locale):t($locale,'手牌','Hand')} · {item.card.id}</small></span></button></div>
  {/if}
 {:else}<span class="empty">{resolvedEmpty}</span>{/each}
</div>
<style>.card-choices{display:flex;flex-wrap:wrap;gap:7px;width:100%;min-width:0}.card-choices.full-cards{gap:10px;align-items:flex-start}.card-choice-full{display:flex;flex-direction:column;align-items:center;gap:4px}.card-choice-full :global(.table-card){--card-width:140px;--card-height:auto;width:140px;min-width:140px;max-width:140px;height:auto;min-height:0;max-height:none;aspect-ratio:375 / 522;flex:0 0 auto}.full-choice-caption{font-size:11px;line-height:14px;padding:2px 7px;border-radius:999px;background:#efe6c4;border:1px solid #b4a77b;color:#3d5347;max-width:140px;text-align:center;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}.card-choice-full.chosen .full-choice-caption{background:#f8e296;border-color:#b98223;color:#4f3808;font-weight:700}.card-choice-wrap{position:relative;width:172px;flex:none}.card-choice{box-sizing:border-box;width:172px;min-width:172px;height:70px;padding:4px;display:flex;align-items:center;gap:7px;text-align:left;background:linear-gradient(#f9f1d6,#e8dfbd);border:1px solid #938d64;border-radius:5px;box-shadow:0 2px 0 #ada179;color:#405548;cursor:pointer}.choice-art{width:48px;height:57px;flex:none;border-radius:3px;overflow:hidden}.choice-art :global(svg){height:100%;width:100%;object-fit:cover}.choice-name{height:58px;min-width:0;display:flex;flex-direction:column;gap:4px}.choice-name b{font-size:12px;line-height:16px;height:32px;display:-webkit-box;line-clamp:2;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden}.choice-name small{font-size:10px;line-height:14px;color:#797553;padding-right:0}.card-choice.chosen{outline:2px solid #d09928;outline-offset:1px;background:#fff6d4}.card-choice:disabled{opacity:.35;cursor:default}.empty{font-size:12px;color:#7b826b;line-height:24px}
@media(max-width:640px){.card-choice-full :global(.table-card){--card-width:110px;--card-height:auto;width:110px;min-width:110px;max-width:110px;aspect-ratio:375 / 522;flex:0 0 auto}.full-choice-caption{max-width:110px;font-size:10px}}</style>
