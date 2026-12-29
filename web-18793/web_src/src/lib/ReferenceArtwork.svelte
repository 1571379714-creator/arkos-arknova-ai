<script lang="ts">
 import {onDestroy,onMount} from 'svelte';
 import type {ReferenceCard} from './reference-types';
 import {referenceArt} from './reference-art';
 import {visualStyle,initializeVisualStyle} from './visual-style';
 export let card:ReferenceCard;
 export let onerror:()=>void=()=>{};
 let failedKey='';let retryKey='';let retryCount=0;let retryTimer:ReturnType<typeof setTimeout>|undefined;
 onMount(initializeVisualStyle);
 onDestroy(()=>{if(retryTimer)clearTimeout(retryTimer)});
 $: if($visualStyle){failedKey='';retryKey='';retryCount=0;}
 $: art=referenceArt(card);
 $: showReference=($visualStyle==='reference'||$visualStyle==='image')&&art!==null&&failedKey!==art.key;
 function handleError(){
  if(!art)return;
  const k=art.key;
  if(retryKey!==k){
   retryKey=k;
   if(retryTimer)clearTimeout(retryTimer);
   retryTimer=setTimeout(()=>{if(art?.key===k){failedKey='';retryCount+=1;}},1200);
   return;
  }
  failedKey=k;
  onerror();
 }
</script>

{#if showReference&&art}
 {#key `${art.key}:${retryCount}`}
  <svg class="reference-artwork" viewBox={`0 0 ${art.width} ${art.height}`} preserveAspectRatio="xMidYMid meet" role="img" aria-label={card.name}>
   <svg class="sprite-crop" x="0" y="0" width={art.width} height={art.height} viewBox={`${art.x} ${art.y} ${art.width} ${art.height}`}>
    <image href={art.src} x="0" y="0" width={art.imageWidth} height={art.imageHeight} preserveAspectRatio={art.x===0&&art.y===0&&art.width===art.imageWidth&&art.height===art.imageHeight?'xMidYMid slice':'xMidYMid meet'} on:error={handleError}/>
   </svg>
  </svg>
 {/key}
{:else}
 <slot/>
{/if}

<style>
 .reference-artwork{display:block;width:100%;height:100%;overflow:hidden}
 .sprite-crop{overflow:hidden}
</style>
