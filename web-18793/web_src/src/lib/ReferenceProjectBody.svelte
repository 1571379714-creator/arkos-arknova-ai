<script lang="ts">
 import type {ReferenceCard} from './reference-types';
 import {referenceArt} from './reference-art';
 import {materialIcon,materialIconUrl,type MaterialIcon} from './material-icons';
 import {projectIconKind} from './card-face';
 export let card:ReferenceCard;
 type SpriteBox={x:number;y:number;w:number;h:number;viewBox:string;href:string;sw:number;sh:number;clip?:string};
 function fitSprite(icon:MaterialIcon|undefined,bx:number,by:number,bw:number,bh:number):SpriteBox|null{
  if(!icon)return null;
  const scale=Math.min(bw/icon.width,bh/icon.height);
  const w=icon.width*scale,h=icon.height*scale;
  return {
   x:bx+(bw-w)/2,y:by+(bh-h)/2,w,h,
   viewBox:`${icon.x} ${icon.y} ${icon.width} ${icon.height}`,
   href:materialIconUrl(icon.file),
   sw:icon.sheetWidth,sh:icon.sheetHeight,
   clip:icon.round?`clip-path:circle(${icon.width/2}px at ${icon.x+icon.width/2}px ${icon.y+icon.height/2}px)`:undefined
  };
 }
 function releaseSizeKind(slot:any):string{
  const vals=String(slot?.condition?.values||'');
  if(vals.includes('4')||vals.includes('5'))return 'size_card_4';
  if(vals.includes('3'))return 'size_card_3';
  return 'size_card_2';
 }
 $: art=referenceArt(card);
 $: facts=card.facts as Record<string,any>;
 $: slots=(facts?.slots||[]) as Array<Record<string,any>>;
 $: mechanism=String(facts?.mechanism||'');
 $: isRelease=mechanism==='release';
 $: isBreed=mechanism==='breed';
 $: iconKind=projectIconKind(facts);
 $: mainIcon=materialIcon(iconKind);
 $: cpIcon=materialIcon('conservation');
 $: repIcon=materialIcon('reputation');
 $: publishRep=(facts?.onPublish||[]).find((e:any)=>e.type==='gain'&&e.resource==='reputation')?.amount??0;
</script>
{#if art?.bodyCrop}
 <svg class="reference-project-body" viewBox={`0 0 ${art.bodyCrop.width} ${art.bodyCrop.height}`} preserveAspectRatio="xMidYMid meet" role="img" aria-label={`${card.name} 原版奖励图示`}>
  <svg width={art.bodyCrop.width} height={art.bodyCrop.height} viewBox={`${art.bodyCrop.x} ${art.bodyCrop.y} ${art.bodyCrop.width} ${art.bodyCrop.height}`} style="overflow:hidden">
   <image href={art.src} width={art.imageWidth} height={art.imageHeight} preserveAspectRatio="xMidYMid meet"/>
  </svg>
 </svg>
{:else if isRelease}
 {@const centers=[46,128,210]}
 <svg class="reference-project-body" viewBox="0 0 336 150" preserveAspectRatio="xMidYMid meet" role="img" aria-label={`${card.name} 放归档位与奖励图示`}>
  {#each slots.slice(0,3) as slot,i}
   {@const cx=centers[i]??(46+i*82)}
   {@const sz=fitSprite(materialIcon(releaseSizeKind(slot)),cx-21,5,42,56)}
   {@const cp=fitSprite(cpIcon,cx-28,85,56,56)}
   <rect x={cx-30} y="34" width="60" height="58" rx="7" fill="#528b43" stroke="#1f5c21" stroke-width="3.5"/>
   {#if sz}<svg x={sz.x} y={sz.y} width={sz.w} height={sz.h} viewBox={sz.viewBox} preserveAspectRatio="none" style="overflow:hidden"><image href={sz.href} width={sz.sw} height={sz.sh}/></svg>{/if}
   {#if cp}<svg x={cp.x} y={cp.y} width={cp.w} height={cp.h} viewBox={cp.viewBox} preserveAspectRatio="none" style="overflow:hidden"><image href={cp.href} width={cp.sw} height={cp.sh}/></svg>{/if}
   <text x={cx} y="112" text-anchor="middle" dominant-baseline="central" class="shield-num">{slot.reward?.conservation??''}</text>
  {/each}
  {#if publishRep>0}
   {@const rep=fitSprite(repIcon,269,80,56,56)}
   <rect x="263" y="64" width="68" height="82" rx="8" fill="#c2bca9" stroke="#7d7767" stroke-width="1.6"/>
   {#if rep}<svg x={rep.x} y={rep.y} width={rep.w} height={rep.h} viewBox={rep.viewBox} preserveAspectRatio="none" style="overflow:hidden"><image href={rep.href} width={rep.sw} height={rep.sh}/></svg>{/if}
   <text x="297" y="106" text-anchor="middle" dominant-baseline="central" class="rep-num">{publishRep}</text>
  {/if}
 </svg>
{:else if isBreed}
 {@const centers=[58,168,278]}
 <svg class="reference-project-body" viewBox="0 0 336 146" preserveAspectRatio="xMidYMid meet" role="img" aria-label={`${card.name} 繁育档位与奖励图示`}>
  {#each slots.slice(0,3) as slot,i}
   {@const cx=centers[i]??(58+i*110)}
   {@const repAmt=Number(slot.reward?.reputation||0)}
   {@const cp=fitSprite(cpIcon,repAmt>0?cx-48:cx-28,80,repAmt>0?52:56,repAmt>0?52:56)}
   {@const rep=repAmt>0?fitSprite(repIcon,cx-2,80,54,54):null}
   <rect x={cx-32} y="18" width="64" height="64" rx="7" fill="#528b43" stroke="#1f5c21" stroke-width="3.5"/>
   {#if cp}<svg x={cp.x} y={cp.y} width={cp.w} height={cp.h} viewBox={cp.viewBox} preserveAspectRatio="none" style="overflow:hidden"><image href={cp.href} width={cp.sw} height={cp.sh}/></svg>{/if}
   <text x={repAmt>0?cx-22:cx} y={repAmt>0?105:107} text-anchor="middle" dominant-baseline="central" class="shield-num" class:compact={repAmt>0}>{slot.reward?.conservation??''}</text>
   {#if rep}
    <svg x={rep.x} y={rep.y} width={rep.w} height={rep.h} viewBox={rep.viewBox} preserveAspectRatio="none" style="overflow:hidden"><image href={rep.href} width={rep.sw} height={rep.sh}/></svg>
    <text x={cx+25} y="105" text-anchor="middle" dominant-baseline="central" class="rep-num">{repAmt}</text>
   {/if}
  {/each}
 </svg>
{:else}
 {@const centers=[60,168,276]}
 <svg class="reference-project-body" viewBox="0 0 336 148" preserveAspectRatio="xMidYMid meet" role="img" aria-label={`${card.name} 条件与保护点数图示`}>
  {#each slots.slice(0,3) as slot,i}
   {@const cx=centers[i]??(60+i*108)}
   {@const iconBox=fitSprite(mainIcon,cx-28,35,56,54)}
   {@const cp=fitSprite(cpIcon,cx-29,86,58,58)}
   <rect x={cx-34} y="29" width="68" height="66" rx="7" fill="#528b43" stroke="#1f5c21" stroke-width="3.5"/>
   {#if iconBox}<svg x={iconBox.x} y={iconBox.y} width={iconBox.w} height={iconBox.h} viewBox={iconBox.viewBox} preserveAspectRatio="none" style="overflow:hidden"><image href={iconBox.href} width={iconBox.sw} height={iconBox.sh} style={iconBox.clip}/></svg>{/if}
   {#if slot.condition?.minimum!==undefined}
    <text x={cx} y="24" text-anchor="middle" dominant-baseline="central" class="tier-num">{slot.condition.minimum}</text>
   {/if}
   {#if cp}<svg x={cp.x} y={cp.y} width={cp.w} height={cp.h} viewBox={cp.viewBox} preserveAspectRatio="none" style="overflow:hidden"><image href={cp.href} width={cp.sw} height={cp.sh}/></svg>{/if}
   <text x={cx} y="114" text-anchor="middle" dominant-baseline="central" class="shield-num">{slot.reward?.conservation??''}</text>
  {/each}
 </svg>
{/if}
<style>
 .reference-project-body{display:block;width:100%;height:100%;min-width:0;min-height:0;overflow:hidden}
 .tier-num{font-family:'Ark Reference Text','Arial Black',Arial,sans-serif;font-size:36px;font-weight:900;fill:#ffffff;stroke:#1f5c21;stroke-width:7px;stroke-linejoin:round;paint-order:stroke fill}
 .shield-num{font-family:'Ark Reference Text','Arial Black',Arial,sans-serif;font-size:32px;font-weight:900;fill:#131a12}
 .shield-num.compact{font-size:29px}
 .rep-num{font-family:'Ark Reference Text','Arial Black',Arial,sans-serif;font-size:24px;font-weight:900;fill:#ffffff}
</style>
