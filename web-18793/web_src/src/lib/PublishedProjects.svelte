<script lang="ts">
 import ProjectStrip from './ProjectStrip.svelte';import GameIcon from './GameIcon.svelte';import type {ReferenceCard} from './reference-types';
 import {locale,t} from './i18n';
 export let count=2;export let items:{card:ReferenceCard;occupied:number[]}[]=[];export let unavailable=false;
 export let onchoose:((id:string,tier:number)=>void)|null=null;export let oninspect:(card:ReferenceCard)=>void=()=>{};
</script>
<section style={`width:${Math.min(100,count*26)}%;--project-slots:${count}`} class="published-projects" aria-label={t($locale,'已打出的保护项目','Published Conservation Projects')}><span class="project-row-mark" title={t($locale,'从手牌打出的保护项目；新项目放最左端，满时移出最右端','Published projects from hand; new projects enter on the left')}><GameIcon kind="conservation" size={28}/></span><div class="published-slots">{#each Array(count) as _,i}{@const item=items[i]}{#if item}<ProjectStrip compact card={item.card} occupied={item.occupied} {unavailable} onchoose={onchoose?tier=>onchoose?.(item.card.id,tier):null} onselect={()=>oninspect(item.card)}/>{:else}<div class="published-empty" aria-label={t($locale,`保护项目空槽 ${i+1}`,`Empty Project Slot ${i+1}`)}></div>{/if}{/each}</div></section>
<style>.published-projects{position:relative;width:90%;box-sizing:border-box;align-self:center;padding:5px;border:2px solid #727a51;border-radius:5px;background:#f1edc4;box-shadow:0 2px 2px #302c174d}.published-slots{display:grid;grid-template-columns:repeat(var(--project-slots),minmax(0,1fr));gap:5px}.published-empty{height:60px;border:1px solid #91946b;border-radius:4px;background:linear-gradient(135deg,#faf7d8,#f0efca 40%,#faf6d3)}.project-row-mark{position:absolute;top:50%;left:-22px;transform:translateY(-50%);background:#90b575;border:2px solid #6b7d56;border-radius:3px;box-shadow:1px 2px #353b3150}.published-slots :global(.project-strip){min-width:0}.published-slots :global(.project-strip){padding:4px;gap:2px}.published-slots :global(.project-identity){width:24px}.published-slots :global(.project-identity svg){width:24px;height:24px}.published-slots :global(.project-tier){width:36px;grid-template-columns:13px 23px}.published-slots :global(.project-reward svg){width:25px;height:25px}.published-slots :global(.project-tier i){width:10px;height:13px}.published-slots :global(.project-reward b){font-size:11px}
@media(max-width:640px){
 .published-projects{width:100%!important;padding:6px;display:flex;align-items:flex-start;gap:6px}
 .project-row-mark{position:static;transform:none;flex:none;display:flex;align-items:center;justify-content:center;padding:2px}
 .published-slots{flex:1;min-width:0;grid-template-columns:repeat(auto-fit,minmax(min(100%,165px),1fr));gap:6px}
 .published-empty{height:52px}
}</style>
