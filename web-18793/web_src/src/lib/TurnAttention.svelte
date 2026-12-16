<script lang="ts">
 import {onMount} from 'svelte';
 export let active=false;export let turnKey='';export let sound=false;export let alertKey='';
 let mounted=false,lastActivity=0,lastPulse=0,pulsing=false,previous='',wasActive=false,prevAlert='';
 function chime(notes:number[]){
  if(!sound||typeof window==='undefined')return;
  const Ctx=(window as any).AudioContext||(window as any).webkitAudioContext;
  if(!Ctx)return;
  try{
   const ctx=new Ctx();
   notes.forEach((freq,i)=>{
    const osc=ctx.createOscillator(),gain=ctx.createGain();
    osc.type='triangle';osc.frequency.value=freq;
    const t=ctx.currentTime+i*0.11;
    gain.gain.setValueAtTime(0.001,t);
    gain.gain.exponentialRampToValueAtTime(0.08,t+0.02);
    gain.gain.exponentialRampToValueAtTime(0.0001,t+0.22);
    osc.connect(gain);gain.connect(ctx.destination);
    osc.start(t);osc.stop(t+0.24);
   });
   setTimeout(()=>void ctx.close?.(),600);
  }catch{}
 }
 $: key=active?turnKey:'';
 $: if(mounted&&key!==previous){previous=key;lastActivity=performance.now();lastPulse=0;pulsing=false;if(active&&!wasActive)chime([523.25,659.25]);wasActive=active;}
 $: if(mounted&&alertKey&&alertKey!==prevAlert){prevAlert=alertKey;chime([440,554.37,659.25]);}else if(mounted&&!alertKey){prevAlert='';}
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
