<script lang="ts">
 import BuildingChoice from './BuildingChoice.svelte';
 import type {Player} from './types';
 import {locale,t} from './i18n';
 export let buildings:Player['enclosures']=[];
 export let selected=0;
 export let mode:'expand'|'saw'='expand';
 export let disabled=false;
 export let onselect:(id:number)=>void=()=>{};
</script>

<div class="enclosure-choices" aria-label={mode==='expand'?t($locale,'选择扩建饲养区','Select Enclosure to Expand'):t($locale,'选择削减饲养区','Select Enclosure to Cut Down')}>
 {#each buildings as b}
  <div class="enclosure-option">
   <BuildingChoice kind={b.kind} cells={b.cells} caption={t($locale,`${b.id}号 · ${b.cells.length}格`,`#${b.id} · ${b.cells.length} hex`)} active={b.id===selected} {disabled} onclick={()=>onselect(b.id)}/>
   <small>{mode==='expand'?t($locale,`${b.cells.length} → ${b.cells.length+1}格`,`${b.cells.length} -> ${b.cells.length+1} hex`):t($locale,'空标准饲养区','Empty Standard')}<br/>{mode==='expand'?(b.animal?t($locale,'已入住 · 扩建+2魅力','Occupied · +2 Appeal'):t($locale,'未入住','Empty')):t($locale,'每格返还2钱币','+2 Money / hex')}</small>
  </div>
 {:else}<p>{t($locale,'没有符合条件的饲养区，可以跳过。','No eligible enclosures; you may skip.')}</p>{/each}
</div>

<style>
 .enclosure-choices{display:flex;flex-wrap:wrap;gap:8px;width:100%;margin:8px 0}.enclosure-option{width:106px;flex:none}.enclosure-option small{display:block;height:32px;margin-top:5px;text-align:center;font:11px/16px Arial,'Microsoft YaHei',sans-serif;color:#56664f;white-space:nowrap}.enclosure-choices p{font-size:12px;color:#76795e}
</style>
