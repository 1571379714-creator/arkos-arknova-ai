<script lang="ts">
 import type {ReferenceCard} from './reference-types';
 import {faceHousing} from './card-face';
 import GameIcon from './GameIcon.svelte';
 export let card:ReferenceCard;
 export let expanded=false;
 $: housing=faceHousing(card);
</script>
{#if housing.length}
 <span class="housing-badges" class:expanded aria-label="专属馆占用空间">
  {#each housing as house}
   <span class="housing-badge" data-housing-kind={house.kind} data-capacity={house.capacity} title={house.hint} aria-label={house.hint}><GameIcon kind={house.icon} size={expanded?23:15}/><b>{house.capacity}</b></span>
  {/each}
 </span>
{/if}
<style>
 .housing-badges{display:flex;flex-wrap:wrap;gap:3px}
 .housing-badge{box-sizing:border-box;display:inline-flex;align-items:center;justify-content:center;gap:2px;min-width:29px;height:23px;padding:1px 3px 1px 1px;border:1px solid #fff9;border-radius:4px;background:#f6eedadb;box-shadow:0 1px 2px #24321d22;color:#344736;white-space:nowrap}
 b{font-size:12px;line-height:1;font-variant-numeric:tabular-nums}
 .expanded{gap:5px}.expanded .housing-badge{min-width:43px;height:32px;padding:2px 5px 2px 2px}.expanded b{font-size:17px}
</style>
