<script lang="ts">
 import BuildingChoice from './BuildingChoice.svelte';import type{Hex}from'./types';
 import {locale,t,trServer} from './i18n';
 export let cells:Hex[]=[];export let kind='enclosure';export let caption='';export let rotation=0;export let flip=false;export let allowFlip=true;export let disabled=false;export let placed=false;
 export let onrotate:()=>void=()=>{};export let onflip:()=>void=()=>{};
</script>
<div class="placement-controls" aria-label={t($locale,'建筑定位与朝向','Building Placement & Orientation')}>
 <BuildingChoice {kind} {cells} caption={trServer(caption,$locale)} active disabled/>
 <div class="placement-tools"><div><button disabled={disabled} on:click={onrotate}>{t($locale,'旋转 · ','Rotate · ')}{rotation*60}°</button><button disabled={disabled||!allowFlip} aria-pressed={flip} on:click={onflip}>{allowFlip?t($locale,'翻面 · ','Flip · ')+(flip?t($locale,'背面','Flipped'):t($locale,'正面','Normal')):t($locale,'不可镜像','No Flip')}</button></div><p>{placed?t($locale,'已固定位置，可继续调整朝向或点击新位置。','Position locked. Rotate/flip or click another hex.'):t($locale,'移到地图上预览，点击固定位置后再确认。','Hover map to preview, click to place, then confirm.')}</p></div>
</div>
<style>.placement-controls{display:flex;align-items:center;gap:12px;min-height:84px;margin:8px 0;padding:7px;background:#eeecd6;border:1px solid #b7b592;border-radius:5px;max-width:100%;box-sizing:border-box}.placement-tools>div{display:flex;gap:7px;flex-wrap:wrap}.placement-tools button{box-sizing:border-box;height:34px;min-width:98px;padding:5px 10px;border:1px solid #8b9b8d;border-radius:4px;background:#f7f5e6;color:#35554b;font:600 12px/20px system-ui}.placement-tools button:disabled{opacity:.55}.placement-tools p{font-size:12px;line-height:18px;margin:6px 0 0}.placement-controls :global(.building-choice:disabled){opacity:1;cursor:default}@media(max-width:560px){.placement-controls{flex-wrap:wrap;justify-content:center;gap:8px;min-height:0}.placement-tools{width:100%}.placement-tools>div{justify-content:center}.placement-tools button{min-width:0;flex:1 1 auto}}</style>
