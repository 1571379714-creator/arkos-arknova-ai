<script lang="ts">
 import CardChoices from './CardChoices.svelte';import type {ReferenceCard,ReferenceDeck} from './reference-types';
 import {locale,t,trServer} from './i18n';
 export let library:ReferenceDeck|null=null;export let display:string[]=[];export let variant=0;export let upgraded=false;export let power=0;export let disabled=false;export let title='精选展示区';
 export let onchoose:(slots:number[])=>void=()=>{};
 let picks:string[]=[];
 $: threshold=variant===3?(upgraded?2:3):(upgraded?3:5);
 $: limit=variant===3&&upgraded&&power>=5?2:1;
 $: picks=picks.filter(id=>display.includes(id)).slice(-limit);
 $: options=display.flatMap((id,i)=>{const card=library?.cards.find(c=>c.id===id);return card?[{card,caption:t($locale,'第'+(i+1)+'槽',`Slot ${i+1}`),disabled:disabled||power<threshold}]:[]});
 function pick(id:string){picks=picks.includes(id)?picks.filter(x=>x!==id):[...picks,id].slice(-limit);}
</script>
{#if variant!==2&&power>=threshold}
 <div class="snap-choice" aria-label={trServer(title,$locale)}><p>{trServer(title,$locale)} · {t($locale,`可选 ${limit===2?'1–2':'1'} 张，不限声望`,`Pick ${limit===2?'1–2':'1'} (any slot)`)}</p><CardChoices cards={options} selected={picks} {disabled} title={trServer(title,$locale)} onselect={pick}/><button disabled={disabled||!picks.length} on:click={()=>onchoose(picks.map(id=>display.indexOf(id)))}>{t($locale,`精选所选 ${picks.length} 张`,`Snap Selected (${picks.length})`)}</button></div>
{/if}
<style>.snap-choice{display:grid;gap:9px;margin:10px 0}.snap-choice p{margin:0;font-size:13px}.snap-choice>button{height:40px;min-width:170px;justify-self:start;border:1px solid #73918b;border-radius:4px;background:#e4ebd7;color:#355449;padding:6px 14px;font-size:13px;cursor:pointer}.snap-choice>button:disabled{opacity:.45;cursor:default}</style>
