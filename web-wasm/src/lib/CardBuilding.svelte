<script lang="ts">
 import GameIcon from './GameIcon.svelte';
 export let building:Record<string,any>;
 $: cells=(building.cells||[]) as number[][];
 $: centers=cells.map(([q,r])=>({x:q*30,y:(r+q/2)*34.641}));
 $: minX=Math.min(...centers.map(h=>h.x))-21;
 $: minY=Math.min(...centers.map(h=>h.y))-21;
 $: width=Math.max(...centers.map(h=>h.x))-minX+21;
 $: height=Math.max(...centers.map(h=>h.y))-minY+21;
 $: placement=building.placement||building;
 const polygon=(x:number,y:number)=>Array.from({length:6},(_,i)=>`${x+19*Math.cos(i*Math.PI/3)},${y+19*Math.sin(i*Math.PI/3)}`).join(' ');
</script>
<div class="card-building">
 <svg viewBox={`${minX} ${minY} ${width} ${height}`} role="img" aria-label={`独有建筑，${cells.length}格原版形状`}>
  {#each centers as h}<polygon points={polygon(h.x,h.y)} fill="#c7b881" stroke="#716b45" stroke-width="1.5"/><path d={`M${h.x-8},${h.y+6}v-11l8-5 8 5v11z`} fill="#687e66"/><path d={`M${h.x-2},${h.y+6}v-7h4v7`} fill="#e6d5a1"/>{/each}
 </svg>
 <div><b>{cells.length}格独有建筑</b><span>{placement.rotationAllowed?'可旋转':'固定朝向'} · {placement.reflectionAllowed?'可镜像':'不可镜像'}</span><div class="terrain-needs">{#if placement.adjacentWaterHexes}<span><GameIcon kind="water" size={22}/>水域 ×{placement.adjacentWaterHexes}</span>{/if}{#if placement.adjacentRockHexes}<span><GameIcon kind="rock" size={22}/>岩石 ×{placement.adjacentRockHexes}</span>{/if}</div></div>
</div>
<style>
 .card-building{display:flex;align-items:center;gap:16px;padding:9px 12px;background:#e6e7cb;border:1px solid #b3b48b;border-radius:5px}.card-building>svg{width:112px;height:94px;flex:none}.card-building>div{min-width:0}.card-building b{display:block;font-size:14px;line-height:22px}.card-building span{font-size:12px;line-height:22px}.terrain-needs{display:flex;flex-wrap:wrap;gap:4px 10px}.terrain-needs span{display:flex;align-items:center;gap:3px}
</style>
