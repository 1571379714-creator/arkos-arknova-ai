<script lang="ts">
 import BuildingChoice from './BuildingChoice.svelte';
 import type {Player} from './types';
 export let buildings:Player['enclosures']=[];
 export let selected=0;
 export let mode:'expand'|'saw'='expand';
 export let disabled=false;
 export let onselect:(id:number)=>void=()=>{};
</script>

<div class="enclosure-choices" aria-label={mode==='expand'?'选择扩建饲养区':'选择削减饲养区'}>
 {#each buildings as b}
  <div class="enclosure-option">
   <BuildingChoice kind={b.kind} cells={b.cells} caption={`${b.id}号 · ${b.cells.length}格`} active={b.id===selected} {disabled} onclick={()=>onselect(b.id)}/>
   <small>{mode==='expand'?`${b.cells.length} → ${b.cells.length+1}格`:'空标准饲养区'}<br/>{mode==='expand'?(b.animal?'已入住 · 扩建+2魅力':'未入住'):'每格返还2钱币'}</small>
  </div>
 {:else}<p>没有符合条件的饲养区，可以跳过。</p>{/each}
</div>

<style>
 .enclosure-choices{display:flex;flex-wrap:wrap;gap:8px;width:100%;margin:8px 0}.enclosure-option{width:106px;flex:none}.enclosure-option small{display:block;height:32px;margin-top:5px;text-align:center;font:11px/16px Arial,'Microsoft YaHei',sans-serif;color:#56664f;white-space:nowrap}.enclosure-choices p{font-size:12px;color:#76795e}
</style>
