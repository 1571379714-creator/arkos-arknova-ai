<script lang="ts">
 import {hexCenter,hexLabelCell} from './hex-outline';
 import type {Hex} from './types';
 type Props={kind:string;path:string;cells:Hex[];radius?:number;capacity?:number;used?:number;owner?:string|number;occupied?:boolean};
 let {kind,path,cells,radius=30,capacity=0,used=0,owner=0,occupied=false}:Props=$props();
 const id=$props.id();
 const colors=['#b93c37','#3686ba','#72994b','#d6ad32'];
 let tokenColor=$derived(colors[Number(owner)]||colors[0]);
 let scale=$derived(radius/30);
 let aquatic=$derived(kind.includes('aquarium')||kind==='tunnel');
 let sponsor=$derived(kind.startsWith('sponsor:'));
 let labelCell=$derived(hexLabelCell(cells));
 // Capacity is independent of the footprint. Some cells carry two sockets.
 // Work from the actual placed cells so every rotation and reflection stays inside its tile.
 let slots=$derived.by(()=>{
  const ordered=[...cells].sort((a,b)=>a.q-b.q||a.r-b.r);
  return ordered.flatMap((cell,i)=>{
   const count=Math.floor(capacity/ordered.length)+(i<capacity%ordered.length?1:0);
   const c=hexCenter(cell,radius),label=cell.q===labelCell.q&&cell.r===labelCell.r;
   return Array.from({length:count},(_,j)=>({x:c.x+(j-(count-1)/2)*18*scale,y:c.y+(label?4:0)*scale}));
  });
 });
</script>
<defs>
 <pattern id={`${id}-surface`} width="60" height="52" patternUnits="userSpaceOnUse" patternTransform={`scale(${scale})`}>
  {#if kind==='kiosk'}
   <rect width="60" height="52" fill="#77828b"/><path d="M0 0H60V15L0 40Z" fill="#aab4b9" opacity=".38"/><path d="M0 43L60 18V52H0Z" fill="#596570" opacity=".25"/><path d="M5 8h16m17 31h13" stroke="#c1c8c8" stroke-width=".7" opacity=".5"/>
  {:else if kind==='pavilion'}
   <rect width="60" height="52" fill="#ce907e"/><path d="M0 3L60 24V0H0Z" fill="#e7b09a" opacity=".55"/><path d="M0 31L60 49V52H0Z" fill="#ab7468" opacity=".3"/><path d="M6 19h9m29 15h10m-29 9h6" stroke="#edc5b0" stroke-width="1" opacity=".65"/>
  {:else if aquatic}
   <rect width="60" height="52" fill="#24517a"/>
  {:else if sponsor}
   <rect width="60" height="52" fill="#b4a1c2"/>
   <path d="M0 13H60M0 39H60M15 0V13M45 13V39M15 39V52" fill="none" stroke="#806d91" stroke-width="1" opacity=".5"/>
   <path d="M0 0H60V3H0ZM0 26H60V28H0Z" fill="#d6cbe0" opacity=".35"/>
  {:else if kind==='large_bird_aviary'}
   <rect width="60" height="52" fill="#83a779"/><path d="M0 44Q17 24 32 41T60 32V52H0Z" fill="#bbc489"/><path d="M0 12Q20 2 30 15T60 9M12 0V52M36 0V52M0 26H60" fill="none" stroke="#476b57" stroke-width=".9" opacity=".32"/><path d="M6 45l3-5 5 4m34-22 4-7 5 5" fill="none" stroke="#3d785c" stroke-width="2"/>
  {:else if kind==='reptile_house'}
   <rect width="60" height="52" fill="#b8b87a"/><path d="M0 32L16 21 29 34 48 22 60 30V52H0Z" fill="#d0bc89"/><path d="M0 0H60V8L0 26Z" fill="#d8d4a8" opacity=".55"/><path d="M8 40L13 31 21 34 24 43Z" fill="#94866a"/><path d="M13 31L21 34 18 39 8 40Z" fill="#c2b08a"/><path d="M44 14l-5 9m4-4 7 1" stroke="#688f57" stroke-width="3" stroke-linecap="round"/>
  {:else if kind==='petting_zoo'}
   <rect width="60" height="52" fill="#a4b87b"/><path d="M0 21Q20 38 60 9" fill="none" stroke="#d8c694" stroke-width="8"/><path d="M5 42h14m-11-4v9m7-9v9M40 39h14m-10-4v9m6-9v9" stroke="#9a7d59" stroke-width="1.4"/><path d="M7 7l-2 5m3-5 3 4M33 46l3-5" stroke="#73905c" stroke-width="1.5"/>
  {:else}
   <rect width="60" height="52" fill={occupied?'#a5b976':'#c8ae73'}/><path d="M0 9L21 4 36 17 60 11V34L40 43 21 36 0 45Z" fill={occupied?'#b7c38d':'#d4bd87'}/><path d="M6 12l2-4m-1 6 4-3M37 44l2-4m-1 5 4-3M51 24h3m-30 0h2" fill="none" stroke={occupied?'#789557':'#a18d5e'} stroke-width="1"/>
  {/if}
 </pattern>
</defs>
<path class="enclosure-body" class:aquarium-building={aquatic} class:sponsor-building={sponsor} d={path} fill={`url(#${id}-surface)`} fill-rule="evenodd" stroke={aquatic?'#374e5c':sponsor?'#685575':'#75603e'} stroke-width={(aquatic?5:4)*scale} stroke-linejoin="round"/>
{#if capacity}
 <g class="capacity-slots" role="group" data-capacity={capacity} data-used-capacity={used} aria-label={`容量 ${capacity}，已占用 ${used}，空余 ${Math.max(0,capacity-used)}`}>
  {#each slots as slot,i}
   <g class="capacity-slot" data-slot={i+1} data-occupied={i<used} transform={`translate(${slot.x} ${slot.y}) scale(${scale})`}>
    <circle r="8" fill="#f4edcf" fill-opacity=".88" stroke="#5d6b56" stroke-width="1.2"/>
    <circle r="5.8" fill="none" stroke="#aaa981" stroke-width=".6"/>
    {#if i<used}<g class="capacity-token" data-token-owner={owner}><path d="M-5-4L3-6 6-3 6 4-2 6-5 3Z" fill={tokenColor} stroke="#33483e" stroke-width=".8"/><path d="M-5-4L3-6 6-3-2-1Z" fill="#fff" opacity=".3"/><path d="M-2-1V6L6 4V-3Z" fill="#182e3c" opacity=".22"/><path d="M-5-4L-2-1 6-3M-2-1V6" fill="none" stroke="#fff" stroke-width=".6" opacity=".55"/></g>{/if}
   </g>
  {/each}
 </g>
{/if}
