<script lang="ts">
 import type {Card} from './types';
 import {label} from './types';
 export let card:Card;
 export let compact=false;
 export let selected=false;
 export let slot=0;
 export let onclick:()=>void=()=>{};
 let failed=false;
 $: appeal=card.effects.filter(e=>e.op==='appeal'&&e.trigger==='play').reduce((n,e)=>n+e.value,0);
</script>
<button class:compact class:selected class="card-tile" on:click={onclick} aria-label={`查看 ${card.name} 的规则`}>
 <div class="card-art" class:sponsor={card.kind==='sponsor'}>
  <div class="art-orbit"></div><span class="creature">{card.icon||'♧'}</span>
  {#if !failed}<img src={`/assets-local/base/${card.id}.webp`} alt="" on:error={()=>failed=true}/>{/if}
  {#if slot}<span class="slot">{slot}</span>{/if}<span class="card-id">{card.id}</span>
  <span class="card-cost">{card.kind==='animal'?card.cost:card.level}<small>{card.kind==='animal'?'₳':'级'}</small></span>
 </div>
 <div class="card-copy"><div class="card-tags">{#each card.tags as tag}<span>{label(tag)}</span>{/each}</div><h3>{card.name}</h3>
 <div class="card-metrics">{#if card.kind==='animal'}<span>⬡ {card.size}</span><span>♥ +{appeal}</span>{:else}<span>持续赞助商</span>{/if}<span class="details-hint">规则 ↗</span></div>
 </div>
</button>
