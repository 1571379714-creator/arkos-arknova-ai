<script lang="ts">
 import GameIcon from './GameIcon.svelte';
 import {locale,t,trServer} from './i18n';

 export let value:number=0;
 export let max:number=0;
 export let disabled:boolean=false;
 export let label:string='';
 export let onchange:(value:number)=>void=()=>{};

 $: limit=Math.min(5,Math.max(0,Math.floor(max)));
 $: resolvedLabel=label?trServer(label,$locale):t($locale,'使用X增强','Use X-Tokens');
</script>

<div class="boost-control" role="group" aria-label={resolvedLabel}>
 <span class="boost-label">{resolvedLabel}</span>
 <div class="boost-options">
  {#each Array(limit+1) as _,n}
   <button type="button" class:chosen={value===n} aria-pressed={value===n} aria-label={`${resolvedLabel} ${n}`} {disabled} on:click={()=>onchange(n)}>
    {#if n===0}<span>{t($locale,'不使用','None')}</span>{:else}<GameIcon kind="x" size={22}/><span>{n}</span>{/if}
   </button>
  {/each}
 </div>
</div>

<style>
 .boost-control{display:flex;align-items:center;gap:8px;flex-wrap:wrap;color:#36564f}
 .boost-label{font-size:12px;white-space:nowrap}
 .boost-options{display:flex;flex-wrap:wrap;gap:5px}
 .boost-options button{box-sizing:border-box;display:flex;align-items:center;justify-content:center;gap:3px;flex:none;width:64px;min-width:64px;height:38px;padding:0;border:1px solid #73918b;border-radius:5px;background:#d8e5d6;color:#36564f;font:inherit;font-size:12px;font-variant-numeric:tabular-nums;cursor:pointer}
 .boost-options button.chosen{outline:2px solid #b98223;outline-offset:-2px;background:#f0dfad}
 .boost-options button:hover:not(:disabled){outline:2px solid #cb982a;outline-offset:1px}
 .boost-options button:disabled{opacity:.4;cursor:default}
</style>
