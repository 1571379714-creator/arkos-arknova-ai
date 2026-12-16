<script lang="ts">
 import {onMount} from 'svelte';
 export let active=false;export let turnKey='';
 let mounted=false,lastActivity=0,lastPulse=0,pulsing=false,previous='';
 $: key=active?turnKey:'';
 $: if(mounted&&key!==previous){previous=key;lastActivity=performance.now();lastPulse=0;pulsing=false;}
 onMount(()=>{
  mounted=true;
  const interact=()=>{lastActivity=performance.now();pulsing=false;};
  document.addEventListener('pointerdown',interact,true);document.addEventListener('keydown',interact,true);
  const timer=setInterval(()=>{const now=performance.now();if(!active||document.hidden){pulsing=false;return;}if(now-lastActivity>=10000&&now-lastPulse>=10000){lastPulse=now;pulsing=true;}else if(now-lastPulse>1300)pulsing=false;},200);
  return()=>{clearInterval(timer);document.removeEventListener('pointerdown',interact,true);document.removeEventListener('keydown',interact,true);};
 });
</script>
{#if pulsing}<div class="turn-attention" aria-hidden="true"></div>{/if}
<style>
 .turn-attention{position:fixed;inset:0;z-index:190;pointer-events:none;border:5px solid #e6ba49;box-shadow:inset 0 0 35px 8px #e6ba4977;animation:edge-pulse 1.2s ease-out both}
 @keyframes edge-pulse{0%,100%{opacity:0}35%{opacity:.9}}
 @media(prefers-reduced-motion:reduce){.turn-attention{animation:none;border-width:3px;box-shadow:none;opacity:.65}}
</style>
