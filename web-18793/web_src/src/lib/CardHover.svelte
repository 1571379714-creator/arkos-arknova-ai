<script lang="ts">
 import {onDestroy} from 'svelte';
 import CardInformation from './CardInformation.svelte';
 import CardRules from './CardRules.svelte';
 import CardConditionSummary from './CardConditionSummary.svelte';
 import {hoveredCard,closeCardHover,keepCardHover,leaveCardHover} from './card-hover';
 import type {ReferenceCard} from './reference-types';
 import type {CardConditions} from './types';
 export let conditions:Record<string,CardConditions>|undefined=undefined;
 export let setup=false;
 export let display:string[]=[];
 let detail:ReferenceCard|null=null;
 let panel:HTMLElement;
 $: status=$hoveredCard?conditions?.[$hoveredCard.card.id]:undefined;
 $: hoverDisplaySlot=$hoveredCard?display.indexOf($hoveredCard.card.id)+1:0;
 function float(node:HTMLElement){
  document.body.appendChild(node);
  const place=()=>{const h=$hoveredCard;if(!h)return;const gap=12,w=node.offsetWidth,height=node.offsetHeight;
   let x=h.anchor.right+gap;
   if(x+w>innerWidth-gap)x=h.anchor.left-w-gap;
   if(x<gap)x=Math.max(gap,Math.min(innerWidth-w-gap,h.anchor.left));
   node.style.left=x+'px';node.style.top=Math.max(gap,Math.min(innerHeight-height-gap,h.anchor.top))+'px';
  };
  const resize=new ResizeObserver(place);resize.observe(node);const unsubscribe=hoveredCard.subscribe(()=>requestAnimationFrame(place));
  return {destroy(){resize.disconnect();unsubscribe();node.remove()}};
 }
 function scroll(e:Event){if(panel&&!panel.contains(e.target as Node))closeCardHover()}
 onDestroy(closeCardHover);
</script>
<svelte:window on:keydown={e=>{if(e.key==='Escape')closeCardHover()}} on:resize={closeCardHover} on:scroll|capture={scroll}/>
{#if $hoveredCard}
 <aside bind:this={panel} use:float class="card-hover-preview" aria-label={`卡面预览 · ${$hoveredCard.card.name}`} on:pointerenter={keepCardHover} on:pointerleave={leaveCardHover}>
  <CardConditionSummary condition={status} setup={setup&&['animal','sponsor'].includes($hoveredCard.card.kind)}/>
  <CardInformation card={$hoveredCard.card} displaySlot={hoverDisplaySlot}/>
  <button class="hover-rules" on:click={()=>{detail=$hoveredCard?.card||null;closeCardHover()}}>查看详细规则 <span>Esc 收起</span></button>
 </aside>
{/if}
{#if detail}{#key detail.key}<CardRules card={detail} condition={conditions?.[detail.id]} {setup} displaySlot={display.indexOf(detail.id)+1} initialDetailed onclose={()=>detail=null}/>{/key}{/if}
<style>
 .card-hover-preview{position:fixed;z-index:900;box-sizing:border-box;width:min(520px,calc(100vw - 24px));max-height:calc(100dvh - 24px);padding:16px;overflow:auto;overscroll-behavior:contain;background:#f5edda;border:1px solid #9b895e;border-radius:10px;box-shadow:0 12px 40px #18291c66;color:#30392c;font-family:Arial,'Microsoft YaHei',sans-serif}
 .hover-rules{box-sizing:border-box;display:flex;align-items:center;justify-content:space-between;width:100%;height:34px;margin:8px 0 0;padding:0 10px;border:1px solid #a7ab88;border-radius:4px;font:12px/1 Arial,'Microsoft YaHei',sans-serif;background:#e2e8d1;color:#375a49;cursor:pointer;white-space:nowrap}.hover-rules span{font-size:10px;color:#6f7766}
</style>
