<script lang="ts">
 import type {ReferenceCard} from './reference-types';
 import {referenceArt} from './reference-art';
 export let card:ReferenceCard;
 $: art=referenceArt(card);
</script>
{#if art}
 <svg class="reference-sponsor-rewards" viewBox={`0 0 ${art.imageWidth} ${art.imageHeight-860}`} preserveAspectRatio="xMidYMid meet" role="img" aria-label="印刷奖励与持续效果图标">
  <svg class="reward-crop" width={art.imageWidth} height={art.imageHeight-860} viewBox={`0 860 ${art.imageWidth} ${art.imageHeight-860}`}>
   <image href={art.src} width={art.imageWidth} height={art.imageHeight} preserveAspectRatio="xMidYMid meet"/>
  </svg>
 </svg>
{/if}
<style>.reference-sponsor-rewards{display:block;width:100%;height:100%;min-width:0;overflow:hidden}.reward-crop{overflow:hidden}</style>
