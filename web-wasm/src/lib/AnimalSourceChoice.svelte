<script lang="ts">
 import BuildingChoice from './BuildingChoice.svelte';import CapacityAllocation from './CapacityAllocation.svelte';
 import type{Player}from'./types';import{label}from'./types';import type{ReferenceCard}from'./reference-types';import type{MapDefinition}from'./map-types';
 import{animalSourceOptions}from'./housing';import type{HousingBoard,SourceChoice}from'./housing';
 export let animal:ReferenceCard|null=null;export let player:Player|null=null;export let board:HousingBoard=[];export let map:MapDefinition|undefined=undefined;export let exclude=0;export let disabled=false;
 export let value:SourceChoice={ready:true};
 let mode='auto';let ordinary=0;let allocation:Record<number,number>={};let previous='';
 $: key=(animal?.id||'')+':'+exclude;
 $: if(key!==previous){previous=key;mode='auto';ordinary=0;allocation={}}
 $: sources=player&&animal?animalSourceOptions(player,board,animal,exclude,map):{families:[],standards:[],auto:{ready:true} as SourceChoice,reason:''};
 $: families=sources.families.filter(sp=>sp.capacity>0);
 $: standards=sources.standards;
 $: need=families.find(sp=>sp.type===mode)?.capacity||0;
 $: selectedFamily=families.find(sp=>sp.type===mode);
 $: value=mode==='auto'?sources.auto:mode==='standard'?{ready:standards.some(b=>b.id===ordinary),enclosures:ordinary?[ordinary]:[]}:{ready:!!selectedFamily&&Object.values(allocation).reduce((a,n)=>a+n,0)===need&&Object.entries(allocation).every(([id,n])=>n>0&&selectedFamily.options.some(o=>o.id===Number(id)&&n<=o.limit)),sourceAllocation:allocation};
 function changeMode(next:string){mode=next;ordinary=0;allocation={}}
</script>
<div class="animal-source-choice" aria-label="选择释放的住房">
 <p>多个来源可选时，可指定要释放的容量或饲养区。特殊馆容量优先；标准饲养区须符合最小尺寸与邻接要求。</p>
 {#if mode==='auto'&&!sources.auto.ready}<p role="status">{sources.reason}</p>{/if}
 <div class="source-modes" role="group" aria-label="住房来源方式">
  <button type="button" class:chosen={mode==='auto'} aria-pressed={mode==='auto'} {disabled} on:click={()=>changeMode('auto')}>自动选择来源</button>
  {#if standards.length}<button type="button" class:chosen={mode==='standard'} aria-pressed={mode==='standard'} {disabled} on:click={()=>changeMode('standard')}>指定标准饲养区</button>{/if}
  {#each families as sp}<button type="button" class:chosen={mode===sp.type} aria-pressed={mode===sp.type} {disabled} on:click={()=>changeMode(sp.type)}>指定{label(sp.type)}容量</button>{/each}
 </div>
 {#if mode==='standard'}<div class="source-enclosures">{#each standards as b}<BuildingChoice kind={b.kind} cells={b.cells} caption={`释放${b.id}号 · ${b.cells.length}格`} active={ordinary===b.id} {disabled} onclick={()=>ordinary=b.id}/>{/each}</div>
 {:else if selectedFamily}<CapacityAllocation options={selectedFamily.options} value={allocation} required={need} {disabled} label="移除来源容量" onchange={next=>allocation=next}/>{/if}
</div>
<style>
 .animal-source-choice{width:100%;border-top:1px solid #b6b693;margin:10px 0;padding-top:7px}.animal-source-choice p{font-size:12px;line-height:18px;margin:3px 0 8px}.source-modes,.source-enclosures{display:flex;flex-wrap:wrap;gap:7px;margin:6px 0}.source-modes button{box-sizing:border-box;width:144px;height:36px;border:1px solid #8b987e;border-radius:4px;background:#f1e9cd;color:#40584a;font:12px/18px Arial,'Microsoft YaHei',sans-serif}.source-modes .chosen{outline:2px solid #b98223;outline-offset:-2px}.source-modes button:disabled{opacity:.4}
</style>
