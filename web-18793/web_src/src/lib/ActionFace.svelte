<script lang="ts">
 import {onMount} from 'svelte';
 import {visualStyle,initializeVisualStyle} from './visual-style';
 import {actionCardImageSrc} from './reference-art';
 import ActionArt from './ActionArt.svelte';import GameIcon from './GameIcon.svelte';
 import type {ReferenceCard} from './reference-types';import {actionFace} from './action-card';
 import {locale,labelL,trServer} from './i18n';
 export let card:ReferenceCard;export let upgraded=false;export let power:number|undefined=undefined;
 let failedSources:Record<string,boolean>={};
 onMount(initializeVisualStyle);
 $: if($visualStyle||$locale){failedSources={};}
 $: face=actionFace(card,upgraded);
 $: localizedActionSource=actionCardImageSrc(face.kind,face.variant,upgraded,$locale);
 $: legacyActionSource=`/reference-cards/actions/${face.kind}_${face.variant}_${upgraded?2:1}.webp`;
 $: referenceSource=$visualStyle==='image'&&!failedSources[localizedActionSource]?localizedActionSource:legacyActionSource;
 $: reference=($visualStyle==='image'||$visualStyle==='reference')&&!failedSources[referenceSource];
 $: accessibleText=[`${labelL(face.kind,$locale)}${face.variant||''} ${upgraded?'II':'I'}`,...face.lines.map(l=>trServer(l,$locale)),trServer(face.tableLabel,$locale),face.values.map((value,i)=>`${i+1}: ${value}`).join('; '),trServer(face.extra,$locale),trServer(face.fullExtra,$locale),power===undefined?'':`X=${power}`].filter(Boolean).join('. ');
</script>
<span class="action-face" class:upgraded class:reference aria-label={accessibleText}>
 {#if reference}
  {#key referenceSource}<img class="reference-face" src={referenceSource} alt="" on:error={()=>{failedSources={...failedSources,[referenceSource]:true}}}/>{/key}
 {:else}
 <span class="face-art"><ActionArt kind={face.kind} {upgraded}/></span>
 <span class="face-title"><GameIcon kind={face.kind} size={18} framed={false}/>{labelL(face.kind,$locale)}{face.variant||''}<i>{upgraded?'II':'I'}</i></span>
 <span class="face-body">{#each face.lines as text}<span>{trServer(text,$locale)}</span>{/each}</span>
 <span class="face-table-label">{trServer(face.tableLabel,$locale)}</span>
 <span class="face-strengths">{#each face.values as value,i}<span class:current={power!==undefined&&Math.min(5,power)===i+1}><small>{i+1}</small><b>{value}</b></span>{/each}</span>
 <span class="face-extra" class:variant={!!face.extra} class:empty={!face.extra}>{#if face.extra}<GameIcon kind="wave" size={16}/><span>{trServer(face.extra,$locale)}</span>{/if}</span>
 {/if}
</span>
<style>
 .action-face.reference{position:relative;display:block}
 :global(.paper-action) .action-face.reference,:global(.actions>button) .action-face.reference{height:100%;min-height:0}
 :global(.arena-shell.bga-layout .table-action-row .paper-action:has(.action-face.reference)){grid-template-rows:minmax(0,1fr)}
 .reference-face{display:block;width:100%;height:100%;object-fit:contain}
 .face-extra.empty{border-top:0}
 .action-face{box-sizing:border-box;width:100%;height:246px;display:grid;grid-template-rows:41px 27px 83px 16px 34px 41px;background:#f5f1dc;color:#314a41;border:2px solid #708c81;border-radius:5px;overflow:hidden;text-align:left;font:12px/18px Arial,'Microsoft YaHei',sans-serif;box-shadow:0 2px 3px #354d3533}
 .action-face.upgraded{border-color:#9a803d;background:#f5ebcb}.face-art{height:41px;overflow:hidden}.face-art :global(svg){width:100%;height:100%}.face-title{display:flex;align-items:center;justify-content:center;gap:5px;background:#3c92a0;color:#fff9df;font-size:15px;font-weight:bold}.upgraded .face-title{background:#ac8642}.face-title i{font-style:normal;font-size:11px;margin-left:2px;border:1px solid #ffffff77;padding:0 3px;line-height:16px}.face-body{padding:5px 7px;display:flex;flex-direction:column;gap:1px}.face-body>span{display:block;line-height:17px;font-size:12px}.face-table-label{font-size:10px;color:#647761;line-height:16px;padding:0 7px}.face-strengths{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));margin:0 6px;border:1px solid #b5c2a6;border-radius:3px;background:#e4ead3;overflow:hidden}.face-strengths>span{text-align:center;border-right:1px solid #b5c2a6;display:flex;flex-direction:column;justify-content:center}.face-strengths>span:last-child{border:0}.face-strengths small{font-size:9px;line-height:12px;color:#647461}.face-strengths b{font-size:12px;line-height:17px;font-weight:bold}.face-strengths .current{background:#e7c873;color:#374a31}.face-extra{margin:4px 5px 0;display:flex;align-items:center;gap:4px;font-size:10px;line-height:15px;color:#728168;border-top:1px solid #c4c9a9}.face-extra.variant{color:#286c7e;background:#e0edf0;border-color:#a6c4c9;border-radius:3px;padding:2px 3px}.face-extra :global(svg){flex:none}.face-extra>span{min-width:0;overflow-wrap:anywhere}
</style>
