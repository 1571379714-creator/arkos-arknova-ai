<script lang="ts">
 import {hexOutline,hexCenter} from './hex-outline';import type {Hex} from './types';import GameIcon from './GameIcon.svelte';
 import {locale,t,labelL,trServer} from './i18n';
 import BuildingSurface from './BuildingSurface.svelte';import {housingCapacity} from './housing';
 export let kind='enclosure';export let cells:Hex[]=[{q:0,r:0}];export let caption='';export let active=false;export let disabled=false;export let onclick:()=>void=()=>{};
 const center=(h:Hex)=>hexCenter(h,11);
 $: cs=cells.map(center);$: minx=Math.min(...cs.map(c=>c.x))-12;$: miny=Math.min(...cs.map(c=>c.y))-12;$: width=Math.max(...cs.map(c=>c.x))-minx+12;$: height=Math.max(...cs.map(c=>c.y))-miny+12;
 $: outline=hexOutline(cells,11);
 $: capacity=housingCapacity[kind]||0;
</script>
<button class="building-choice" class:active disabled={disabled} on:click={onclick} aria-label={`${trServer(caption,$locale)||`${labelL(kind,$locale)} ${cells.length}${t($locale,'格',' hex')}`}${capacity?` · ${t($locale,'容量','Cap ')}${capacity}`:''}`} aria-pressed={active} data-building-kind={kind} data-cell-count={cells.length} data-capacity={capacity||undefined}><span class="building-art"><svg viewBox={`${minx} ${miny} ${width} ${height}`} aria-hidden="true"><BuildingSurface {kind} path={outline} {cells} radius={11} {capacity}/>{#if ['kiosk','pavilion'].includes(kind)}<svg x={cs[0].x-7} y={cs[0].y-8} width="14" height="14"><GameIcon {kind} size={14} framed={false}/></svg>{/if}</svg></span><b>{trServer(caption,$locale)||`${labelL(kind,$locale)} · ${cells.length}${t($locale,'格','h')}`}</b></button>
<style>.building-choice{box-sizing:border-box;display:flex;align-items:center;flex-direction:column;justify-content:center;gap:3px;width:106px;min-width:106px;height:70px;padding:4px;border:1px solid #918c69;border-radius:5px;background:linear-gradient(#f5eed4,#e1dfc0);color:#495a43;cursor:pointer}.building-art{height:41px;width:86px;display:flex;align-items:center;justify-content:center}.building-art svg{height:100%;max-width:74px}.building-choice b{font-size:11px;line-height:16px;font-weight:500;white-space:nowrap}.building-choice.active{outline:2px solid #d49d29;background:#fff1cb}.building-choice:disabled{opacity:.4;cursor:default}</style>
