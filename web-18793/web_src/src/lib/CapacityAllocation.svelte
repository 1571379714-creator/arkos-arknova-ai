<script lang="ts">
 import BuildingChoice from './BuildingChoice.svelte';
 import {locale,t,labelL,trServer} from './i18n';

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

<section class="capacity-allocation" aria-label={trServer(label,$locale)}>
 <div class="capacity-heading"><strong>{trServer(label,$locale)}</strong><span aria-live="polite">{t($locale,'已分配 ','Allocated ')}{required===0?0:total} / {required}</span></div>
 <div class="capacity-options">
  {#each options as option (option.id)}
   <div class="capacity-option">
    <BuildingChoice kind={option.kind} cells={option.cells} caption={t($locale,`${option.id}号 · ${labelL(option.kind,'zh')}`,`#${option.id} · ${labelL(option.kind,'en')}`)} disabled/>
    <div class="capacity-info"><strong>{t($locale,`${option.id}号 · ${labelL(option.kind,'zh')}`,`#${option.id} · ${labelL(option.kind,'en')}`)}</strong><span>{t($locale,'已用 ','Used ')}{option.used} / {option.capacity}</span></div>
    {#if required===0}
     <button type="button" class="zero-choice" class:chosen={zeroSelected===option.id} aria-pressed={zeroSelected===option.id} aria-label={t($locale,`选择${option.id}号馆零容量位置`,`Select #${option.id} (0 capacity)`)} disabled={disabled} on:click={()=>chooseZero(option.id)}>{t($locale,'选择0容量位置','Select (0 cap)')}</button>
    {:else}
     <div class="capacity-stepper" aria-label={t($locale,`${option.id}号馆容量分配`,`#${option.id} capacity`)}>
      <button type="button" aria-label={t($locale,`${option.id}号馆减少容量`,`Decrease #${option.id}`)} disabled={disabled||(value[option.id]??0)<=0} on:click={()=>adjust(option.id,-1)}>−</button>
      <output aria-label={t($locale,`${option.id}号馆已分配容量`,`#${option.id} allocated`)}>{value[option.id]??0}</output>
      <button type="button" aria-label={t($locale,`${option.id}号馆增加容量`,`Increase #${option.id}`)} disabled={disabled||(value[option.id]??0)>=option.limit||total>=required} on:click={()=>adjust(option.id,1)}>+</button>
     </div>
    {/if}
   </div>
  {:else}<p class="capacity-empty">{t($locale,'没有可分配的特殊馆。','No eligible special enclosures.')}</p>{/each}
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
