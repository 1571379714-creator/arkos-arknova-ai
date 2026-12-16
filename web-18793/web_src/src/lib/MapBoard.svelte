<script lang="ts">
 import {continentColors} from './continent-colors';
 import TerrainDefs from './TerrainDefs.svelte';import TerrainDetail from './TerrainDetail.svelte';import MapBonus from './MapBonus.svelte';import GameIcon from './GameIcon.svelte';import type {MapDefinition,MapCell} from './map-types';import {bonusSymbol} from './map-types';import type{Hex}from'./types';
 export let map:MapDefinition;export let building=false;export let rotation=0;export let flip=false;export let size=3;export let buildII=false;export let compact=false;export let onselect:(c:MapCell)=>void=()=>{};
 let hover:MapCell|null=null;
 const center=(h:Hex)=>({x:49+h.q*42,y:60+(h.r+h.q/2)*48.5});
 const poly=(h:Hex)=>Array.from({length:6},(_,i)=>{const a=i*Math.PI/3,c=center(h);return `${c.x+27.6*Math.cos(a)},${c.y+27.6*Math.sin(a)}`}).join(' ');
 const shapes:Record<number,Hex[]>={1:[{q:0,r:0}],2:[{q:0,r:0},{q:1,r:0}],3:[{q:0,r:0},{q:1,r:0},{q:0,r:1}],4:[{q:0,r:0},{q:1,r:0},{q:0,r:1},{q:1,r:1}],5:[{q:0,r:0},{q:1,r:0},{q:2,r:0},{q:0,r:1},{q:1,r:1}]};
 $: preview=building&&hover?(shapes[size]||[]).map(h=>{let{q,r}=h;if(flip)[q,r]=[r,q];for(let i=0;i<rotation;i++)[q,r]=[-r,q+r];return{q:q+hover!.q,r:r+hover!.r}}):[];
 const continentNames:Record<string,string>={americas:'美洲',europe:'欧洲',asia:'亚洲',africa:'非洲',australia:'澳洲'};
 const sectorNames:Record<string,string>={north:'上区',east:'右区',south:'下区',west:'左区'};
 const sectorColors:Record<string,string>={north:'#d2c991',east:'#b8c99d',south:'#b2c7c0',west:'#c3b8d0'};
 const regionColor=continentColors;
 const initial=(h:Hex)=>map.startingBuildings?.find(b=>b.cells.some(c=>c[0]===h.q&&c[1]===h.r));
 const special=(h:Hex)=>{const x=map.mapSpecialAbility;if(!x)return false;return [...(x.cells||[]),...(x.activationCells||[]),...(x.cell?[x.cell]:[])].some(c=>c[0]===h.q&&c[1]===h.r)};
 $: previewValid=preview.length>0&&preview.every(h=>map.cells.some(c=>c.q===h.q&&c.r===h.r&&c.terrain==='land'&&(!c.requiresBuildII||buildII))&&!initial(h))&&preview.some(h=>map.startingBuildings.length?map.startingBuildings.some(b=>b.cells.some(c=>Math.max(Math.abs(c[0]-h.q),Math.abs(c[1]-h.r),Math.abs(c[0]+c[1]-h.q-h.r))===1)):map.cells.find(c=>c.q===h.q&&c.r===h.r)?.isBorder);
 function title(c:MapCell){return `${c.q}, ${c.r} · ${c.terrain==='water'?'水域':c.terrain==='rock'?'岩石':'陆地'}${c.continentArea?' · '+continentNames[c.continentArea]+'区':''}${c.regionId?' · '+sectorNames[c.regionId]:''}${c.requiresBuildII?' · 需要建造 II':''}${c.placementBonusId?' · '+(map.placementBonusDefinitions[c.placementBonusId]?.nameZh||c.placementBonusId):''}${special(c)?' · 地图特性位置':''}`;}
</script>
<svg viewBox="0 0 435 390" role="img" aria-label={`地图 ${map.id} ${map.nameZh}，${map.cells.length} 个六角格`} class:compact>
 <title>地图 {map.id} · {map.nameZh}。逐格查看地形、奖励与建造 II 限制。</title>
 <TerrainDefs prefix={`map-${map.id}`}/>
 <rect x="2" y="2" width="431" height="386" rx="9" fill={`url(#map-${map.id}-grass)`} stroke="#e2d5a3" stroke-width="4"/>
 {#each map.cells as h}{@const c=center(h)}{@const b=initial(h)}
 <g role="button" tabindex={compact?-1:0} aria-label={title(h)} on:mouseenter={()=>hover=h} on:focus={()=>hover=h} on:click={()=>{hover=h;onselect(h)}} on:keydown={e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();hover=h;onselect(h)}}}>
 <title>{title(h)}</title><polygon points={poly(h)} fill={b?'#c2a26b':h.terrain==='water'?`url(#map-${map.id}-grass)`:h.terrain==='rock'?`url(#map-${map.id}-grass)`:h.continentArea?regionColor[h.continentArea]:h.regionId?sectorColors[h.regionId]:`url(#map-${map.id}-land)`} stroke="#efe0b1" stroke-width="1.5"/>
 {#if h.continentArea}<text x={c.x} y={c.y+19} class="region-label">{continentNames[h.continentArea]}</text>{/if}
 <TerrainDetail x={c.x} y={c.y} terrain={h.terrain} prefix={`map-${map.id}`}/>
 {#if special(h)}<circle cx={c.x} cy={c.y} r="16" fill="#344832" fill-opacity=".7" stroke="#f8db70" stroke-width="1.5"/><text x={c.x} y={c.y+5} class="special">{map.mapSpecialAbility?.id==='hollywood_hills'?'H':map.mapSpecialAbility?.id==='artificial_intelligence'?'AI':'★'}</text>{/if}
 {#if b}<svg x={c.x-14} y={c.y-14} width="28" height="28"><GameIcon kind={b.definitionId==='kiosk'?'kiosk':'enclosure'} size={28} framed={false}/></svg>{:else if h.placementBonusId}<rect x={c.x-14} y={c.y-12} width="28" height="24" rx="5" fill="#f7df73" stroke="#fff4bd"/><svg x={c.x-14} y={c.y-14} width="28" height="28" viewBox="0 0 32 32"><MapBonus id={h.placementBonusId}/></svg>{/if}
 {#if h.requiresBuildII}<rect x={c.x-9} y={c.y+(h.placementBonusId?-23:-9)} width="18" height="18" rx="3" fill="#ac75a3"/><text x={c.x} y={c.y+(h.placementBonusId?-10:4)} class="gate">II</text>{/if}
 {#if preview.some(v=>v.q===h.q&&v.r===h.r)}<polygon points={poly(h)} fill={previewValid?'#78985c':'#a34131'} fill-opacity=".8" stroke="#fff0a4" stroke-width="3"/>{/if}
 </g>{/each}
 <text x="217" y="376" class="caption">{map.id} · {map.nameZh} · 原版几何 / 自绘组件</text>
</svg>
{#if !compact}<p class="cell-note" aria-live="polite">{hover?title(hover):'点击地图格查看覆盖奖励与限制'}{building&&preview.length?previewValid?' · 开局位置合法':' · 此开局位置不可建造':''}</p>{/if}
<style>svg{width:100%;display:block}svg:not(.compact){max-height:520px}text{text-anchor:middle;font:700 12px system-ui;fill:#383722;pointer-events:none}.region-label{font-size:7px;font-weight:500;fill:#4c4a3c}.special,.gate{fill:#fff}.gate{font-size:9px}.caption{font-size:10px;fill:#3c522a}.cell-note{font:12px/1.5 system-ui;color:#52604a;box-sizing:border-box;height:42px;overflow:auto;scrollbar-gutter:stable;margin:7px 0 0}[role=button]{cursor:pointer;outline:none}[role=button]:focus polygon:first-of-type{stroke:#fff8c7;stroke-width:3}</style>
