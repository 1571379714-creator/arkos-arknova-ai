<script lang="ts">
 import {continentColors} from './continent-colors';
 import TerrainDefs from './TerrainDefs.svelte';import TerrainDetail from './TerrainDetail.svelte';import type {Hex} from './types';import {label} from './types';import MapBonus from './MapBonus.svelte';import GameIcon from './GameIcon.svelte';
 import type {MapDefinition} from './map-types';
 import {hexCenter as center,hexOutline,hexLabelCell} from './hex-outline';
 import BuildingSurface from './BuildingSurface.svelte';import {housingCapacity,usedCapacity} from './housing';
 export let definition:MapDefinition|undefined=undefined;
 export let mapId='';
 export let ownerKey:string|number='';
 export let board:(Hex&{area?:string;terrain:string;restricted?:boolean;bonus?:string})[]=[];
 export let enclosures:{id:number;cells:Hex[];animal?:string;kind:string;spaces?:Record<string,number>}[]=[];
 export let selected=0;
 export let picking=false;export let picks:Hex[]=[];export let onpick:(h:Hex)=>void=()=>{};
 export let preview:Hex[]=[];export let onhover:(h:Hex|null)=>void=()=>{};
 export let choosingEnclosure=false;export let onenclosure:(id:number)=>void=()=>{};
 export let eligibleEnclosures:number[]|null=null;
 export let previewEnclosures:number[]=[];
 $: selectableEnclosureIds=new Set(eligibleEnclosures??enclosures.map(e=>e.id));
 $: previewEnclosureIds=new Set(previewEnclosures);
 let focused:Hex|null=null;
 function activate(h:Hex){const e=enclosures.find(e=>e.cells.some(c=>c.q===h.q&&c.r===h.r));if(choosingEnclosure&&e){if(selectableEnclosureIds.has(e.id))onenclosure(e.id);return}if(picking)onpick(h)}
 const points=(h:Hex)=>Array.from({length:6},(_,i)=>{const a=Math.PI*i/3,c=center(h);return `${c.x+29*Math.cos(a)},${c.y+29*Math.sin(a)}`}).join(' ');
 $: centers=board.map(h=>center(h));
 $: xmin=Math.min(0,...centers.map(c=>c.x))-36;
 $: ymin=Math.min(0,...centers.map(c=>c.y))-36;
 $: xmax=Math.max(0,...centers.map(c=>c.x))+36;
 $: ymax=Math.max(0,...centers.map(c=>c.y))+36;
 const areaColors=continentColors;
 const regionColors:Record<string,string>={north:'#ddc498',east:'#c5cf94',south:'#9abdb3',west:'#cca6aa'};
 $: metadata=new Map(definition?.cells.map(c=>[`${c.q},${c.r}`,c])||[]);
 const feature=(h:Hex)=>{const a=definition?.mapSpecialAbility;return !!a&&(a.cell?.[0]===h.q&&a.cell?.[1]===h.r||[...(a.cells||[]),...(a.activationCells||[])].some(c=>c[0]===h.q&&c[1]===h.r))};
 $: boardCells=board.map(h=>({...h,enclosure:enclosures.find(e=>e.cells.some(c=>c.q===h.q&&c.r===h.r)),meta:metadata.get(`${h.q},${h.r}`)}));
 $: tiles=enclosures.filter(e=>e.cells.length).map(e=>({...e,path:hexOutline(e.cells),center:center(hexLabelCell(e.cells)),capacity:housingCapacity[e.kind]||0,used:usedCapacity(e)}));
 $: previewPath=hexOutline(preview);
 $: pickedPath=hexOutline(picks);
</script>
<svg class="live-zoo" viewBox={`${xmin} ${ymin} ${xmax-xmin} ${ymax-ymin}`} role="img" aria-label="当前服务器局面的动物园与饲养区编号" on:pointerleave={()=>onhover(null)}>
 <title>地图 {mapId} · {definition?.nameZh||'动物园'}。标准饲养区数字为格数，特殊馆圆槽为容量，玩家颜色方块表示占用，小编号对应建筑。</title>
 <TerrainDefs prefix={`live-${mapId}`}/><rect x={xmin} y={ymin} width={xmax-xmin} height={ymax-ymin} fill={`url(#live-${mapId}-grass)`}/>
 <g class="terrain-layer" pointer-events="none">
 {#each boardCells as h}
  {@const c=center(h)}{@const e=h.enclosure}
  <polygon points={points(h)} fill={h.terrain!=='land'?`url(#live-${mapId}-grass)`:areaColors[h.area||'']||`url(#live-${mapId}-land)`} stroke="#a8aa76" stroke-width="1"/>
  {#if !e}
   {#if h.terrain!=='land'}<TerrainDetail x={c.x} y={c.y} terrain={h.terrain} prefix={`live-${mapId}`}/>
   {:else}
    {#if h.bonus}<g data-motion-key={`zoo:${ownerKey}:bonus:${h.q},${h.r}`}><rect x={c.x-16} y={c.y-15} width="32" height="30" rx="6" fill="#f3d885" stroke="#fff0b5"/><svg x={c.x-14} y={c.y-14} width="28" height="28" viewBox="0 0 32 32"><MapBonus id={h.bonus}/></svg></g>{/if}
    {#if h.restricted}<rect x={c.x-9} y={c.y+(h.bonus?-28:-9)} width="18" height="18" rx="3" fill="#a87d9e"/><text x={c.x} y={c.y+(h.bonus?-15:4)} class="locked">II</text>
    {:else if mapId==='12'&&((h.q===0&&h.r===5)||(h.q===8&&h.r===-4))}<text x={c.x} y={c.y+4} class="bonus">AI</text>{/if}
   {/if}
   {#if h.meta?.regionId}<polygon points={points(h)} fill="none" stroke={regionColors[h.meta.regionId]} stroke-width="5"/>{/if}
   {#if feature(h)}<rect x={c.x-19} y={c.y+13} width="38" height="13" rx="3" fill="#415744" stroke="#ecd083"/><text x={c.x} y={c.y+23} class="feature-label">{definition?.mapSpecialAbility?.id==='hollywood_hills'?'H':definition?.mapSpecialAbility?.id==='artificial_intelligence'?'AI':definition?.nameZh}</text>{/if}
  {/if}
 {/each}
 </g>
 <g class="building-layer" pointer-events="none">
 {#each tiles as e (`${ownerKey}:${e.id}`)}
  <g class="enclosure-tile" data-building-id={e.id} data-building-kind={e.kind} data-cell-count={e.cells.length} data-capacity={e.capacity||undefined} data-used-capacity={e.capacity?e.used:undefined} data-motion-key={`zoo:${ownerKey}:building:${e.id}`} data-motion-value={JSON.stringify([e.path,e.kind,e.animal,e.spaces])}>
   <title>{e.id}号 · {label(e.kind)} · 占地{e.cells.length}格{e.capacity?` · 容量${e.capacity} · 已占用${e.used} · 空余${Math.max(0,e.capacity-e.used)}`:e.animal?' · 已占用':''}</title>
   <BuildingSurface kind={e.kind} path={e.path} cells={e.cells} capacity={e.capacity} used={e.used} owner={ownerKey} occupied={!!e.animal}/>
   <path class="enclosure-fence" d={e.path} fill="none" stroke={e.kind.startsWith('sponsor:')?'#e7ddee':e.kind.includes('aquarium')||e.kind==='tunnel'?'#dce4df':'#f4e7be'} stroke-width="1.2" stroke-dasharray={e.kind.startsWith('sponsor:')||e.kind.includes('aquarium')||e.kind==='tunnel'?undefined:'3 2'} stroke-linejoin="round"/>
   {#if choosingEnclosure&&selectableEnclosureIds.has(e.id)}<path class="enclosure-eligible" d={e.path} fill="none" stroke={e.id===selected?'#edab27':'#2a8c6e'} stroke-width={e.id===selected?5:2.5} stroke-dasharray={e.id===selected?undefined:'5 3'} stroke-linejoin="round"/>{:else if previewEnclosureIds.has(e.id)}<path class="enclosure-hover-eligible" d={e.path} fill="#2a8c6e" fill-opacity=".14" stroke="#248573" stroke-width="3" stroke-dasharray="6 3" stroke-linejoin="round"/>{/if}
   {#if ['kiosk','pavilion'].includes(e.kind)}
    <svg x={e.center.x-16} y={e.center.y-19} width="32" height="32"><GameIcon kind={e.kind} size={32} framed={false}/></svg>
   {:else if e.kind.startsWith('sponsor:')}
    <rect x={e.center.x-14} y={e.center.y-16} width="28" height="28" rx="5" fill="#f0e8f5" stroke="#685575"/>
    <svg x={e.center.x-11} y={e.center.y-13} width="22" height="22"><GameIcon kind="sponsors" size={22} framed={false}/></svg>
   {:else if e.capacity}
    <svg x={e.center.x-19} y={e.center.y-22} width="16" height="16"><GameIcon kind={e.kind==='tunnel'?'aquarium':e.kind} size={16} framed={false}/></svg>
    <rect x={e.center.x-1} y={e.center.y-20} width="24" height="13" rx="3" fill="#f7edce" fill-opacity=".92" stroke="#ad915a" stroke-width=".6"/>
    <text x={e.center.x+11} y={e.center.y-10} class="capacity-count">{e.used}/{e.capacity}</text>
   {:else}
    <rect class="enclosure-size-badge" x={e.center.x-14} y={e.center.y-15} width="28" height="28" rx="6" fill="#f7edce" stroke="#ad915a"/>
    <text x={e.center.x} y={e.center.y+5} class="enclosure-size">{e.cells.length}</text>
   {/if}
   <text x={e.center.x} y={e.center.y+23} class="enclosure-id">#{e.id}</text>
   {#if !e.capacity&&e.animal}<circle cx={e.center.x+19} cy={e.center.y-16} r="6" fill="#426549" stroke="#faf1cb"/><path d={`M${e.center.x+16},${e.center.y-16}l2,2 4,-4`} fill="none" stroke="#fff6d3" stroke-width="1.5"/>{/if}
  </g>
 {/each}
 </g>
 <g class="placement-layer" pointer-events="none">
  {#if picking&&pickedPath}<path class="placement-selected" d={pickedPath} fill="#eac060" fill-opacity=".2" stroke="#b76f13" stroke-width="3.5" stroke-linejoin="round"/>{/if}
  {#if picking&&previewPath}<path class="placement-preview" d={previewPath} data-cell-count={preview.length} fill="#eff5d4" fill-opacity=".66" stroke="#366d76" stroke-width="3" stroke-dasharray="7 3" stroke-linejoin="round"/>{/if}
 </g>
 <g class="map-hit-layer">
 {#each boardCells as h}
  {@const e=h.enclosure}
  {@const enabled=!!(picking&&(!choosingEnclosure||!e)||choosingEnclosure&&e&&selectableEnclosureIds.has(e.id))}
  <g class="map-cell" role="button" tabindex={enabled?0:-1} aria-disabled={!enabled} aria-label={e?`${choosingEnclosure?'选择饲养区 ':''}${e.id}号 ${label(e.kind)}${housingCapacity[e.kind]?` · 容量${housingCapacity[e.kind]} · 已占用${usedCapacity(e)}`:''} · 地图格 ${h.q},${h.r}`:`地图格 ${h.q},${h.r}`} on:pointerenter={()=>{if(picking)onhover(choosingEnclosure&&e?null:h)}} on:focus={()=>{focused=h;if(picking)onhover(choosingEnclosure&&e?null:h)}} on:blur={()=>{focused=null;onhover(null)}} on:click={()=>activate(h)} on:keydown={ev=>{if(enabled&&(ev.key==='Enter'||ev.key===' ')){ev.preventDefault();activate(h)}}}>
   <title>{h.q},{h.r} · {e?`${e.id}号 ${label(e.kind)} · 占地${e.cells.length}格${housingCapacity[e.kind]?` · 容量${housingCapacity[e.kind]} · 已占用${usedCapacity(e)}`:''}`:h.terrain==='land'?'陆地':h.terrain==='water'?'水域':'岩石'}{!e&&h.bonus?' · '+(definition?.placementBonusDefinitions[h.bonus]?.nameZh||h.bonus):''}{!e&&h.restricted?' · 建造II':''}</title>
   <polygon points={points(h)} fill="transparent"/>
  </g>
 {/each}
 </g>
 {#if focused&&(picking||choosingEnclosure)}<g class="map-focus-layer" pointer-events="none"><polygon points={points(focused)} fill="none" stroke="#fff6d4" stroke-width="4"/><polygon points={points(focused)} fill="none" stroke="#3a6770" stroke-width="1.8"/></g>{/if}
</svg>
<style>
 .live-zoo{width:100%;max-height:395px;display:block;filter:drop-shadow(1px 3px 2px #433a2833)}text{text-anchor:middle;pointer-events:none}.locked{font:12px sans-serif;fill:#fff2d9}.bonus{font:bold 12px sans-serif;fill:#79784c}.feature-label{font:bold 8px sans-serif;fill:#fff4cf}.enclosure-size{font:bold 20px Georgia,serif;fill:#58482e}.capacity-count{font:bold 9px Arial,sans-serif;fill:#485749}.enclosure-id{font:bold 8px sans-serif;fill:#57482e;paint-order:stroke;stroke:#eee3bd;stroke-width:2px;stroke-linejoin:round}.map-cell{outline:none!important}.map-cell[tabindex="0"]{cursor:pointer}
</style>
