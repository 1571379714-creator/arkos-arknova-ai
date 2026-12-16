<script lang="ts">
 import type {Catalog,Hex,Player} from './types';
 export let board:Catalog['board'];export let player:Player|undefined=undefined;export let preview:Hex[]=[];export let onpick:(h:Hex)=>void=()=>{};
 const x=(h:Hex)=>42+h.q*42+h.r*21;const y=(h:Hex)=>39+h.r*37;
 const points=(h:Hex)=>Array.from({length:6},(_,i)=>{const a=(60*i-30)*Math.PI/180;return `${x(h)+23*Math.cos(a)},${y(h)+23*Math.sin(a)}`}).join(' ');
 const occupant=(h:Hex)=>player?.enclosures.find(e=>e.cells.some(c=>c.q===h.q&&c.r===h.r));
 const selected=(h:Hex)=>preview.some(c=>c.q===h.q&&c.r===h.r);
</script>
<svg class="zoo-map" viewBox="0 0 443 281" role="img" aria-label="训练林地六角地图，可点击放置饲养区">
 <defs><pattern id="water-lines" width="12" height="8" patternUnits="userSpaceOnUse"><path d="M0 4q3-3 6 0t6 0" fill="none" stroke="#9fcdc9" stroke-width="1"/></pattern><filter id="hex-shadow"><feDropShadow dx="0" dy="2" stdDeviation="1" flood-opacity=".06"/></filter></defs>
 <path d="M14 47Q32 13 68 16L291 16Q310 14 324 37L430 219Q451 259 415 269L155 269Q133 267 121 245Z" fill="#d9dfc8" opacity=".48"/>
 {#each board as cell}
  {@const enc=occupant(cell)}
  <g role="button" tabindex="0" aria-label={`${cell.q},${cell.r} ${cell.terrain}${enc?' 建筑'+enc.id:''}`} on:click={()=>onpick({q:cell.q,r:cell.r})} on:keydown={e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();onpick({q:cell.q,r:cell.r})}}} class="hex-cell" class:preview={selected(cell)}>
   <polygon points={points(cell)} class:water={cell.terrain==='water'} class:rock={cell.terrain==='rock'} class:occupied={!!enc?.animal} class:built={!!enc} class:preview={selected(cell)} filter="url(#hex-shadow)"/>
   {#if cell.terrain==='water'}<polygon points={points(cell)} fill="url(#water-lines)" class="water-overlay"/>{/if}
   <text x={x(cell)} y={y(cell)+4} text-anchor="middle" class="hex-label">{enc?(enc.animal?'♥':enc.kind==='kiosk'?'⌂':enc.kind==='pavilion'?'✿':String(enc.id)):cell.terrain==='rock'?'▲':cell.terrain==='water'?'≈':cell.bonus==='money'?'₳5':cell.bonus==='x'?'X':cell.bonus==='reputation'?'★':cell.bonus==='card'?'▤':cell.bonus==='conservation'?'♧':cell.restricted?'II':''}</text>
  </g>
 {/each}
 <text x="25" y="278" class="map-caption">TRAINING GROVE / 原创训练地图</text>
</svg>
