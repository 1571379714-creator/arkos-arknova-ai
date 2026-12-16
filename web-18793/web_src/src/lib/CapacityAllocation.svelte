<script lang="ts">
 import BuildingChoice from './BuildingChoice.svelte';
 import {label as kindLabel} from './types';

 type Option={id:number;kind:string;cells:{q:number;r:number}[];limit:number;used:number;capacity:number};
 export let options:Option[]=[];
 export let value:Record<number,number>={};
 export let required=0;
 export let disabled=false;
 export let label='分配特殊馆容量';
 export let onchange:(value:Record<number,number>)=>void=()=>{};

 $: total=Object.values(value).reduce((sum,n)=>sum+n,0);
 $: zeroSelected=required===0&&Object.keys(value).length===1?options.find(option=>Object.prototype.hasOwnProperty.call(value,option.id)&&value[option.id]===0)?.id:undefined;

 function adjust(id:number,delta:number){
  if(disabled||required<=0)return;
  const option=options.find(item=>item.id===id);
  if(!option)return;
  const current=value[id]??0;
  const nextAmount=current+delta;
  if(nextAmount<0||nextAmount>option.limit||total+delta>required)return;
  const next={...value};
  if(nextAmount===0)delete next[id];else next[id]=nextAmount;
  onchange(next);
 }

 function chooseZero(id:number){
  if(disabled||required!==0||!options.some(option=>option.id===id))return;
  onchange({[id]:0});
 }
</script>

<section class="capacity-allocation" aria-label={label}>
 <div class="capacity-heading"><strong>{label}</strong><span aria-live="polite">已分配 {required===0?0:total} / {required}</span></div>
 <div class="capacity-options">
  {#each options as option (option.id)}
   <div class="capacity-option">
    <BuildingChoice kind={option.kind} cells={option.cells} caption={`${option.id}号 · ${kindLabel(option.kind)}`} disabled/>
    <div class="capacity-info"><strong>{option.id}号 · {kindLabel(option.kind)}</strong><span>已用 {option.used} / {option.capacity}</span></div>
    {#if required===0}
     <button type="button" class="zero-choice" class:chosen={zeroSelected===option.id} aria-pressed={zeroSelected===option.id} aria-label={`选择${option.id}号馆零容量位置`} disabled={disabled} on:click={()=>chooseZero(option.id)}>选择0容量位置</button>
    {:else}
     <div class="capacity-stepper" aria-label={`${option.id}号馆容量分配`}>
      <button type="button" aria-label={`${option.id}号馆减少容量`} disabled={disabled||(value[option.id]??0)<=0} on:click={()=>adjust(option.id,-1)}>−</button>
      <output aria-label={`${option.id}号馆已分配容量`}>{value[option.id]??0}</output>
      <button type="button" aria-label={`${option.id}号馆增加容量`} disabled={disabled||(value[option.id]??0)>=option.limit||total>=required} on:click={()=>adjust(option.id,1)}>+</button>
     </div>
    {/if}
   </div>
  {:else}<p class="capacity-empty">没有可分配的特殊馆。</p>{/each}
 </div>
</section>

<style>
 .capacity-allocation{width:100%;min-width:0;margin:8px 0;color:#405548}
 .capacity-heading{display:flex;align-items:center;justify-content:space-between;gap:12px;margin-bottom:8px;font:13px/20px Arial,'Microsoft YaHei',sans-serif}
 .capacity-heading span{white-space:nowrap;font-weight:700}
 .capacity-options{display:flex;flex-wrap:wrap;gap:9px}
 .capacity-option{box-sizing:border-box;width:228px;flex:1 1 210px;max-width:100%;min-width:0;min-height:130px;padding:8px;display:grid;grid-template-columns:106px 1fr;grid-template-rows:70px auto;column-gap:9px;row-gap:7px;border:1px solid #aaa681;border-radius:6px;background:#f4efd9}
 .capacity-info{display:flex;flex-direction:column;justify-content:center;gap:5px;min-width:0;font:11px/15px Arial,'Microsoft YaHei',sans-serif}
 .capacity-info strong{font-size:12px;line-height:17px}.capacity-info span{color:#63705a}
 .capacity-stepper,.zero-choice{grid-column:1 / -1;align-self:end}
 .capacity-stepper{display:flex;align-items:center;justify-content:center;gap:12px}
 .capacity-stepper button{width:34px;min-width:34px;max-width:34px;flex:0 0 34px;height:30px;padding:0;border:1px solid #849276;border-radius:4px;background:#fff8df;color:#405548;font:bold 20px/28px Arial,sans-serif;cursor:pointer}
 .capacity-stepper output{min-width:35px;text-align:center;font:bold 16px/30px Arial,sans-serif}
 .zero-choice{width:100%;height:30px;border:1px solid #849276;border-radius:4px;background:#fff8df;color:#405548;font:12px/28px Arial,'Microsoft YaHei',sans-serif;cursor:pointer}
 .zero-choice.chosen{outline:2px solid #d49d29;background:#fff1cb}
 button:disabled{opacity:.45;cursor:default}
 .capacity-empty{margin:4px 0;color:#76795e;font-size:12px}
</style>
