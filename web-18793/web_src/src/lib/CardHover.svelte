<script lang="ts">
 import {onDestroy} from 'svelte';
 import CardInformation from './CardInformation.svelte';
 import CardRules from './CardRules.svelte';
 import CardConditionSummary from './CardConditionSummary.svelte';
 import {hoveredCard,closeCardHover,keepCardHover,leaveCardHover} from './card-hover';
 import type {ReferenceCard} from './reference-types';
 import type {CardConditions} from './types';
 import {locale,t,cardNameL,trServer} from './i18n';
 import {visualStyle} from './visual-style';
 import {fullCardImageSrc} from './reference-art';
 export let conditions:Record<string,CardConditions>|undefined=undefined;
 export let setup=false;
 export let display:string[]=[];
 let detail:ReferenceCard|null=null;
 let panel:HTMLElement;
 let failedHoverImg='';
 $: if($visualStyle||$locale){failedHoverImg='';}
 $: status=$hoveredCard?conditions?.[$hoveredCard.card.id]:undefined;
 $: hoverDisplaySlot=$hoveredCard?display.indexOf($hoveredCard.card.id)+1:0;
 $: hoverFullSrc=$hoveredCard&&$visualStyle==='image'?fullCardImageSrc($hoveredCard.card,$locale):null;
 $: showHoverFullImg=!!hoverFullSrc&&failedHoverImg!==hoverFullSrc;
 $: blockedReasons=status&&status.playable===false?(status.reasons||[]).flatMap(text=>String(text||'').split('；').map(s=>s.trim()).filter(Boolean)):[];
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
 <aside bind:this={panel} use:float class="card-hover-preview" aria-label={t($locale,`卡面预览 · ${$hoveredCard.card.name}`,`Card preview · ${cardNameL($hoveredCard.card,'en')}`)} on:pointerenter={keepCardHover} on:pointerleave={leaveCardHover}>
  {#if status&&status.playable===false}
   <section class="hover-unplayable-coach" role="status" aria-label={t($locale,'暂不可打原因','Cannot play right now')}>
    <div class="hover-unplayable-head">
     <strong>{t($locale,'暂不可打原因','Why unplayable')}</strong>
     <span>{status.context==='project'?t($locale,'保护项目','Project'):status.context==='preview'?t($locale,'按当前资源','Current resources'):t($locale,'实时条件','Live check')}</span>
    </div>
    {#if blockedReasons.length}
     <ul>{#each blockedReasons as reason}<li>{trServer(reason,$locale)}</li>{/each}</ul>
    {:else}
     <p>{t($locale,'当前回合阶段或行动条件暂不满足，无法打出此牌。','Current phase or action conditions do not allow playing this card.')}</p>
    {/if}
   </section>
  {:else}
   <CardConditionSummary condition={status} setup={setup&&['animal','sponsor'].includes($hoveredCard.card.kind)}/>
  {/if}
  {#if showHoverFullImg&&hoverFullSrc}
   <div class="hover-full-art-wrap">
    {#key hoverFullSrc}<img class="hover-full-art" src={hoverFullSrc} alt={cardNameL($hoveredCard.card,$locale)} on:error={()=>{failedHoverImg=hoverFullSrc||''}}/>{/key}
    {#if hoverDisplaySlot>0&&($hoveredCard.card.kind==='animal'||$hoveredCard.card.kind==='sponsor')}
     <div class="hover-slot-note">{t($locale,`展示区第 ${hoverDisplaySlot} 槽 · 直打需加付 +${hoverDisplaySlot} 钱币`,`Display slot ${hoverDisplaySlot} · +${hoverDisplaySlot} money to play directly`)}</div>
    {/if}
    {#if $hoveredCard.card.liveValues?.cost&&$hoveredCard.card.liveValues.cost.current!==$hoveredCard.card.liveValues.cost.printed}
     <div class="hover-slot-note live">{t($locale,`实时费用：${$hoveredCard.card.liveValues.cost.current}（原价 ${$hoveredCard.card.liveValues.cost.printed}）`,`Live cost: ${$hoveredCard.card.liveValues.cost.current} (printed ${$hoveredCard.card.liveValues.cost.printed})`)}</div>
    {/if}
    {#if $hoveredCard.card.liveValues?.level&&$hoveredCard.card.liveValues.level.current!==$hoveredCard.card.liveValues.level.printed}
     <div class="hover-slot-note live">{t($locale,`实时等级：${$hoveredCard.card.liveValues.level.current}（原级 ${$hoveredCard.card.liveValues.level.printed}）`,`Live level: ${$hoveredCard.card.liveValues.level.current} (printed ${$hoveredCard.card.liveValues.level.printed})`)}</div>
    {/if}
   </div>
  {:else}
   <CardInformation card={$hoveredCard.card} displaySlot={hoverDisplaySlot}/>
  {/if}
  <button class="hover-rules" on:click={()=>{detail=$hoveredCard?.card||null;closeCardHover()}}>{t($locale,'查看详细规则','View full rules')} <span>{t($locale,'Esc 收起','Esc to close')}</span></button>
 </aside>
{/if}
{#if detail}{#key detail.key}<CardRules card={detail} condition={conditions?.[detail.id]} {setup} displaySlot={display.indexOf(detail.id)+1} initialDetailed onclose={()=>detail=null}/>{/key}{/if}
<style>
 .card-hover-preview{position:fixed;z-index:900;box-sizing:border-box;width:min(540px,calc(100vw - 24px));max-height:calc(100dvh - 24px);padding:14px;overflow:auto;overscroll-behavior:contain;background:#f5edda;border:1px solid #9b895e;border-radius:10px;box-shadow:0 12px 40px #18291c66;color:#30392c;font-family:Arial,'Microsoft YaHei',sans-serif}
 .hover-full-art-wrap{display:flex;flex-direction:column;align-items:center;gap:8px}
 .hover-full-art{display:block;width:auto;max-width:min(460px,100%);max-height:76dvh;height:auto;object-fit:contain;border-radius:10px;box-shadow:0 6px 20px #18241844;image-rendering:-webkit-optimize-contrast}
 .hover-slot-note{width:100%;box-sizing:border-box;padding:5px 9px;border-radius:5px;background:#e8ebd7;border:1px solid #aeb89a;color:#2e4a38;font-size:12px;text-align:center;font-weight:600}
 .hover-slot-note.live{background:#dcf0e5;border-color:#72a98b;color:#1b4d37}
 .hover-unplayable-coach{margin:0 0 12px;padding:9px 11px;border:1px solid #c19a70;border-left:4px solid #a85432;border-radius:5px;background:#f8e6ce;color:#6e3823;font-size:12.5px;line-height:1.5}
 .hover-unplayable-head{display:flex;align-items:center;justify-content:space-between;gap:8px;margin-bottom:4px}
 .hover-unplayable-head strong{font-size:13px;color:#5f2c19}
 .hover-unplayable-head span{font-size:10.5px;padding:1px 6px;border-radius:999px;border:1px solid #c99d73;background:#fdf3e3;color:#7c4727}
 .hover-unplayable-coach ul{margin:4px 0 0;padding-left:18px}
 .hover-unplayable-coach li{margin:2px 0}
 .hover-unplayable-coach p{margin:4px 0 0}
 .hover-rules{box-sizing:border-box;display:flex;align-items:center;justify-content:space-between;width:100%;height:34px;margin:8px 0 0;padding:0 10px;border:1px solid #a7ab88;border-radius:4px;font:12px/1 Arial,'Microsoft YaHei',sans-serif;background:#e2e8d1;color:#375a49;cursor:pointer;white-space:nowrap}.hover-rules span{font-size:10px;color:#6f7766}
</style>
