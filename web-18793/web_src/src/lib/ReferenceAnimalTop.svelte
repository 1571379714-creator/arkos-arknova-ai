<script context="module" lang="ts">
 let nextMoneyClip=0;
</script>
<script lang="ts">
 import type {ReferenceCard} from './reference-types';
 import type {CardLiveValue} from './types';
 import {materialIcon,materialIconUrl} from './material-icons';
 import {housingFacts} from './housing';
 import {faceRequirements} from './card-face';

 export let card:ReferenceCard;
 export let liveCost:CardLiveValue|undefined=undefined;
 const moneyClipId=`ref-money-clip-${++nextMoneyClip}`;

 $: facts=card.facts as Record<string,any>;
 $: forbidden=facts.canBeInStandardEnclosure===false;
 $: water=Number(facts.water||0);
 $: rock=Number(facts.rock||0);
 $: special=housingFacts(card).specialEnclosures||[];

 function enclosureKey(isForbidden:boolean,rockCount:number,waterCount:number){
  const prefix=isForbidden?'enclosure_forbidden':'enclosure_regular';
  if(rockCount>=2)return `${prefix}_rock_rock`;
  if(rockCount>=1&&waterCount>=1)return `${prefix}_rock_water`;
  if(rockCount>=1)return `${prefix}_rock`;
  if(waterCount>=2)return `${prefix}_water_water`;
  if(waterCount>=1)return `${prefix}_water`;
  return prefix;
 }

 $: encAtlas=materialIcon(enclosureKey(forbidden,rock,water));
 $: hasTerrain=water>0||rock>0;
 $: moneyAtlas=materialIcon('money_badge');
 $: reefAtlas=facts.isReefDweller?materialIcon('reef_banner'):null;
 $: attackType=(facts.abilities||[]).find((a:any)=>['venom','constriction','hypnosis','pilfering'].includes(String(a.type)))?.type;
 $: attackAtlas=attackType?materialIcon(String(attackType)):null;

 // Water/rock adjacency is rendered directly on the enclosure hexagon, so omit them from red prerequisite ribbons.
 $: prereqItems=faceRequirements(card).filter(r=>r.icon!=='water'&&r.icon!=='rock');
 $: prereqBadges=(()=>{
  const items:{icon:string;value?:string;hint:string}[]=[];
  for(const r of prereqItems){
   const n=r.value&&/^\d+$/.test(r.value)?Number(r.value):1;
   const isNumericThresh=r.icon==='reputation'||r.icon==='appeal';
   if(!isNumericThresh&&n>1&&n<=4){
    for(let k=0;k<n;k++)items.push({icon:r.icon,hint:r.hint});
   }else{
    items.push({icon:r.icon,value:r.value,hint:r.hint});
   }
  }
  return items;
 })();

 $: costText=String(liveCost?liveCost.current:(facts.cost??'—'));
 $: costDiscounted=!!liveCost&&liveCost.current!==liveCost.printed;

 $: specialOffset=encAtlas?(hasTerrain?(special.length>=2?88:102):72):8;
 $: spStep=special.length>=2?49:55;
 $: dockW=Math.max(78,(hasTerrain?(special.length>=2?90:104):74)+(special.length>0?special.length*spStep+4:6));
 const SPECIAL_LAYOUT:Record<string,{w:number;cx:number;cy:number}>={
  petting_zoo:{w:53,cx:12.4,cy:23.8},
  reptile_house:{w:46,cx:24.8,cy:32.0},
  large_bird_aviary:{w:48,cx:25.8,cy:28.4},
  aquarium:{w:50,cx:26.0,cy:37.5},
 };
 function fitBox(atlas:{width:number;height:number},bx:number,by:number,bw:number,bh:number){
  const s=Math.min(bw/atlas.width,bh/atlas.height);
  const width=atlas.width*s,height=atlas.height*s;
  return {x:bx+(bw-width)/2,y:by+(bh-height)/2,width,height};
 }
</script>

<svg class="reference-animal-top" viewBox="0 0 377 301" preserveAspectRatio="none" aria-hidden="true">
 <defs>
  <linearGradient id={`${moneyClipId}-sleeve`} x1="0" y1="0" x2="0" y2="1">
   <stop offset="0%" stop-color="#87857f"/>
   <stop offset="100%" stop-color="#6d6b66"/>
  </linearGradient>
  <linearGradient id={`${moneyClipId}-tab`} x1="0" y1="0" x2="0" y2="1">
   <stop offset="0%" stop-color="#e5e9f0"/>
   <stop offset="100%" stop-color="#ced5e2"/>
  </linearGradient>
  <clipPath id={moneyClipId}>
   <rect x="11" y="64" width="54" height="54" rx="12"/>
  </clipPath>
 </defs>
 <!-- Top-left enclosure & cost dock (compact height to give prerequisites room) -->
 <g class="an-shadow">
  <path d={`M 0 0 H ${dockW} V 110 Q ${dockW} 126 ${dockW-16} 126 H 0 Z`} fill={`url(#${moneyClipId}-sleeve)`} fill-opacity="0.94"/>
  <!-- Row 1: Standard/Forbidden enclosure hex + Special enclosure -->
  {#if encAtlas}
   {@const ew=hasTerrain?(special.length>=2?80:92):60}
   {@const eh=52}
   {@const eb=fitBox(encAtlas,6,6,ew,eh)}
   <svg x={eb.x} y={eb.y} width={eb.width} height={eb.height} viewBox={`${encAtlas.x} ${encAtlas.y} ${encAtlas.width} ${encAtlas.height}`} preserveAspectRatio="none" overflow="hidden">
    <image href={materialIconUrl(encAtlas.file)} width={encAtlas.sheetWidth} height={encAtlas.sheetHeight}/>
   </svg>
   {@const hexCx=hasTerrain?eb.x+eb.width*0.32:eb.x+eb.width*0.5}
   <text x={hexCx} y="32" text-anchor="middle" dominant-baseline="central" class="enc-num" class:dark={forbidden}>{facts.size??'—'}</text>
  {/if}
  {#each special as house, i}
   {@const spAtlas=materialIcon(house.type)}
   {@const spPos=SPECIAL_LAYOUT[house.type]||{w:48,cx:24,cy:32}}
   {@const sx=specialOffset+i*spStep}
   {#if spAtlas}
    {@const sb=fitBox(spAtlas,sx,6,spPos.w,52)}
    <svg x={sb.x} y={sb.y} width={sb.width} height={sb.height} viewBox={`${spAtlas.x} ${spAtlas.y} ${spAtlas.width} ${spAtlas.height}`} preserveAspectRatio="none" overflow="hidden">
     <image href={materialIconUrl(spAtlas.file)} width={spAtlas.sheetWidth} height={spAtlas.sheetHeight}/>
    </svg>
    <text x={sx+spPos.cx} y={spPos.cy} text-anchor="middle" dominant-baseline="central" class="sp-num">{house.capacity}</text>
   {/if}
  {/each}

  <!-- Row 2: Printed / live money cost coin (official white-bordered rounded rectangle) -->
  <rect x="11" y="64" width="54" height="54" rx="12" fill="#2d3337"/>
  {#if moneyAtlas}
   <svg x="11" y="64" width="54" height="54" viewBox={`${moneyAtlas.x} ${moneyAtlas.y} ${moneyAtlas.width} ${moneyAtlas.height}`} preserveAspectRatio="none" clip-path={`url(#${moneyClipId})`} overflow="hidden">
    <image href={materialIconUrl(moneyAtlas.file)} width={moneyAtlas.sheetWidth} height={moneyAtlas.sheetHeight}/>
   </svg>
  {/if}
  <rect x="11" y="64" width="54" height="54" rx="12" fill="none" stroke="#ffffff" stroke-width="3"/>
  <text x="38" y="91.5" text-anchor="middle" dominant-baseline="central" class="cost-num" class:discounted={costDiscounted}>{costText}</text>
  {#if costDiscounted && liveCost}
   <rect x="71" y="79" width="34" height="24" rx="6" fill="#235c47" stroke="#c8f2dc" stroke-width="1.5"/>
   <text x="88" y="91" text-anchor="middle" dominant-baseline="central" class="orig-strike">{liveCost.printed}</text>
  {/if}
 </g>

 <!-- Left red prerequisite pills (larger scale matching right tag tabs, vertical stack with gaps) -->
 {#if prereqBadges.length > 0}
  {@const rw=74}
  {@const pillH=prereqBadges.length>=4?38:prereqBadges.length===3?48:50}
  {@const gap=prereqBadges.length>=4?4:prereqBadges.length===3?6:8}
  {@const step=pillH+gap}
  {@const topY=prereqBadges.length>=4?132:prereqBadges.length===3?134:136}
  {@const rEnd=pillH/2}
  {@const cx=rw-26}
  {@const iconSize=prereqBadges.length>=4?32:prereqBadges.length===3?40:42}
  <g class="prereq-column">
   {#each prereqBadges as req, i}
    {@const ry=topY+i*step}
    {@const cy=ry+rEnd}
    {@const badge=materialIcon(req.icon==='animals'?'animals_ii':req.icon)}
    {@const showOverlayVal=!!req.value&&req.icon!=='animals'&&req.icon!=='action'&&!req.icon.endsWith('_ii')&&req.icon!=='partner'&&req.icon!=='university'}
    <g class="an-shadow prereq-pill">
     <path d={`M 0 ${ry} H ${rw-rEnd} A ${rEnd} ${rEnd} 0 0 1 ${rw-rEnd} ${ry+pillH} H 0 Z`} fill="#dd5749"/>
     {#if badge}
      {@const bb=fitBox(badge,cx-iconSize/2,cy-iconSize/2,iconSize,iconSize)}
      <circle cx={cx} cy={cy} r={rEnd-2} fill="#ffffff"/>
      <svg x={bb.x} y={bb.y} width={bb.width} height={bb.height} viewBox={`${badge.x} ${badge.y} ${badge.width} ${badge.height}`} preserveAspectRatio="none" overflow="hidden">
       <image href={materialIconUrl(badge.file)} width={badge.sheetWidth} height={badge.sheetHeight} clip-path={badge.round?`circle(${badge.width/2}px at ${badge.x+badge.width/2}px ${badge.y+badge.height/2}px)`:undefined}/>
      </svg>
      {#if showOverlayVal}
       <text x={cx} y={cy+1} text-anchor="middle" dominant-baseline="central" class="req-val">{req.value}</text>
      {/if}
     {:else}
      <circle cx={cx} cy={cy} r={rEnd-2} fill="#f7eed7" stroke="#fff" stroke-width="2"/>
      <text x={cx} y={cy+1} text-anchor="middle" dominant-baseline="central" class="req-val dark">{req.value||'!'}</text>
     {/if}
    </g>
   {/each}
  </g>
 {/if}

 <!-- Top-right animal category & continent vertical frosted tabs (matched with sponsor tabs) -->
 {#each card.tags as tag, i}
  {@const badge=materialIcon(tag)}
  {@const tw=54}
  {@const tx=377-6-tw-i*57}
  <g class="an-shadow">
   <path d={`M ${tx} 0 H ${tx+tw} V 47 A 27 27 0 0 1 ${tx} 47 Z`} fill={`url(#${moneyClipId}-tab)`} fill-opacity="0.93"/>
   {#if badge}
    {@const tb=fitBox(badge,tx+4,24,46,46)}
    <circle cx={tx+27} cy="47" r="24" fill="#ffffff"/>
    <svg x={tb.x} y={tb.y} width={tb.width} height={tb.height} viewBox={`${badge.x} ${badge.y} ${badge.width} ${badge.height}`} preserveAspectRatio="none" overflow="hidden">
     <image href={materialIconUrl(badge.file)} width={badge.sheetWidth} height={badge.sheetHeight} clip-path={badge.round?`circle(${badge.width/2}px at ${badge.x+badge.width/2}px ${badge.y+badge.height/2}px)`:undefined}/>
    </svg>
   {/if}
  </g>
 {/each}

 <!-- Marine Reef Dweller coral banner -->
 {#if reefAtlas}
  {@const rb=fitBox(reefAtlas,267,84,110,66)}
  <g class="an-shadow">
   <svg x={rb.x} y={rb.y} width={rb.width} height={rb.height} viewBox={`${reefAtlas.x} ${reefAtlas.y} ${reefAtlas.width} ${reefAtlas.height}`} preserveAspectRatio="none" overflow="hidden">
    <image href={materialIconUrl(reefAtlas.file)} width={reefAtlas.sheetWidth} height={reefAtlas.sheetHeight}/>
   </svg>
  </g>
 {/if}

 <!-- Venom / Constriction / Hypnosis / Pilfering octagon badge -->
 {#if attackAtlas}
  {@const ab=fitBox(attackAtlas,307,233,58,58)}
  <g class="an-shadow">
   <svg x={ab.x} y={ab.y} width={ab.width} height={ab.height} viewBox={`${attackAtlas.x} ${attackAtlas.y} ${attackAtlas.width} ${attackAtlas.height}`} preserveAspectRatio="none" overflow="hidden">
    <image href={materialIconUrl(attackAtlas.file)} width={attackAtlas.sheetWidth} height={attackAtlas.sheetHeight}/>
   </svg>
  </g>
 {/if}
</svg>

<style>
 .reference-animal-top{position:absolute;inset:0;width:100%;height:100%;pointer-events:none;z-index:2}
 .an-shadow{filter:drop-shadow(1px 2px 3px rgba(15,20,17,0.52))}
 .enc-num,.sp-num,.cost-num,.req-val{font-family:'Ark Reference Numbers','Ark Reference Text',Arial,sans-serif;font-weight:700;fill:#ffffff;paint-order:stroke;stroke:rgba(20,24,22,0.55);stroke-width:1.4px;stroke-linejoin:round;filter:drop-shadow(0 1px 2px rgba(0,0,0,0.68))}
 .enc-num{font-size:31px}
 .enc-num.dark{fill:#24211b;stroke:rgba(255,255,255,0.75);stroke-width:1.4px;filter:drop-shadow(0 1px 1px rgba(255,255,255,0.55))}
 .sp-num{font-size:19px;fill:#ffffff;stroke:rgba(18,24,20,0.72);stroke-width:2px}
 .cost-num{font-size:32px;stroke:none;filter:drop-shadow(0 1.5px 2px rgba(0,0,0,0.7))}
 .cost-num.discounted{fill:#a8ffcf}
 .orig-strike{font-family:'Ark Reference Numbers','Ark Reference Text',Arial,sans-serif;font-size:15px;font-weight:700;fill:#d6f2e2;text-decoration:line-through}
 .req-val{font-size:27px;stroke:rgba(20,24,22,0.68);stroke-width:2px}
 .req-val.dark{fill:#2b362b;stroke:none;font-size:20px}
</style>
