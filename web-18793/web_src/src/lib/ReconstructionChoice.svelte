<script lang="ts">
 import BuildingChoice from './BuildingChoice.svelte';
 import type {Hex,Player} from './types';
 import {label} from './types';
 import {locale,t} from './i18n';
 type Tile=Player['enclosures'][number];
 export let enclosures:Tile[]=[];
 export let busy=false;
 export let onsubmit:(command:Record<string,unknown>)=>void=()=>{};
 export let onpreview:(value:{enclosures:Tile[];picks:Hex[];choosing:boolean})=>void=()=>{};
 let chosen:number[]=[];
 let placing=false;
 let moves:{building:number;cells:Hex[]}[]=[];
 let active=0;
 let rotation=0;
 let flip=false;
 let origin:Hex|null=null;
 let hoverOrigin:Hex|null=null;
 $: tile=enclosures.find(b=>b.id===active);
 $: preview=tile&&(hoverOrigin||origin)?transform(tile.cells,rotation,flip,(hoverOrigin||origin)!):[];
 $: onpreview({enclosures:placing?[...enclosures.filter(b=>!chosen.includes(b.id)),...moves.map(m=>({...enclosures.find(b=>b.id===m.building)!,cells:m.cells}))]:enclosures,picks:preview,choosing:!placing});
 function transform(cells:Hex[],turn:number,mirror:boolean,at:Hex){
  const first=cells[0];return cells.map(c=>{let q=c.q-first.q,r=c.r-first.r;if(mirror)[q,r]=[r,q];for(let i=0;i<turn;i++)[q,r]=[-r,q+r];return {q:q+at.q,r:r+at.r}});
 }
 export function pickBuilding(id:number){if(busy||placing)return;chosen=chosen.includes(id)?chosen.filter(n=>n!==id):chosen.length<3?[...chosen,id]:chosen}
 export function pickAnchor(h:Hex){if(!busy&&placing&&active)origin={q:h.q,r:h.r}}
 export function hoverAnchor(h:Hex|null){hoverOrigin=!busy&&placing&&active?h:null}
 function start(){placing=true;edit(chosen[0])}
 function edit(id:number){active=id;moves=moves.filter(m=>m.building!==id);rotation=0;flip=false;origin=null;hoverOrigin=null}
 function put(){if(!tile||!origin)return;moves=[...moves,{building:active,cells:transform(tile.cells,rotation,flip,origin)}];const next=chosen.find(id=>!moves.some(m=>m.building===id));active=next||0;rotation=0;flip=false;origin=null;hoverOrigin=null}
 function reset(){chosen=[];placing=false;moves=[];active=0;origin=null;hoverOrigin=null}
</script>

<div class="reconstruction-choice" aria-label={t($locale,'重建建筑搬迁','Reconstruction Relocation')}>
 {#if !placing}
  <p>{t($locale,'选择至多3栋建筑，也可直接点地图上的建筑。','Select up to 3 buildings (or click them directly on the map).')}</p>
  <div class="tiles">{#each enclosures as b}<BuildingChoice kind={b.kind} cells={b.cells} caption={t($locale,`${b.id}号 · ${b.cells.length}格`,`#${b.id} · ${b.cells.length} hex`)} active={chosen.includes(b.id)} disabled={busy||!chosen.includes(b.id)&&chosen.length===3} onclick={()=>pickBuilding(b.id)}/>{/each}</div>
  <div class="buttons"><button class="primary" disabled={busy||!chosen.length} on:click={start}>{t($locale,`开始摆放 · ${chosen.length}/3`,`Start Placing · ${chosen.length}/3`)}</button><button disabled={busy} on:click={()=>onsubmit({kind:'choice',choice:'skip'})}>{t($locale,'跳过搬迁','Skip')}</button></div>
 {:else}
  <p>{t($locale,`已拿起 ${chosen.length} 栋。移到地图上预览，点击固定位置后放好；全部摆好后统一确认。`,`Picked up ${chosen.length} building(s). Hover on map to preview, click to place each, then confirm all.`)}</p>
  <div class="tiles">{#each chosen as id}{@const b=enclosures.find(e=>e.id===id)!}<BuildingChoice kind={b.kind} cells={b.cells} caption={t($locale,`${id}号 · ${moves.some(m=>m.building===id)?'已摆放':'待摆放'}`,`#${id} · ${moves.some(m=>m.building===id)?'Placed':'Pending'}`)} active={active===id} disabled={busy} onclick={()=>edit(id)}/>{/each}</div>
  {#if tile}<div class="buttons"><button disabled={busy} on:click={()=>rotation=(rotation+5)%6}>{t($locale,'左转','Rotate L')}</button><button disabled={busy} on:click={()=>rotation=(rotation+1)%6}>{t($locale,'右转','Rotate R')}</button><button disabled={busy||tile.kind.startsWith('sponsor:')||tile.kind==='tunnel'} on:click={()=>flip=!flip}>{t($locale,'翻面','Flip')}</button><button class="primary" disabled={busy||!origin} on:click={put}>{t($locale,`放好 ${active} 号`,`Place #${active}`)}</button></div>{/if}
  <p class="placement-order">{t($locale,'摆放顺序：','Order: ')}{moves.map(m=>t($locale,m.building+'号','#'+m.building)).join(' → ')||t($locale,'请点地图选择位置','Click map to choose space')}</p>
  <div class="buttons"><button class="primary" disabled={busy||moves.length!==chosen.length} on:click={()=>onsubmit({kind:'choice',choice:'relocate',relocations:moves})}>{t($locale,'确认全部搬迁','Confirm Relocation')}</button><button disabled={busy} on:click={reset}>{t($locale,'重选建筑','Reselect')}</button><button disabled={busy} on:click={()=>onsubmit({kind:'choice',choice:'skip'})}>{t($locale,'跳过搬迁','Skip')}</button></div>
 {/if}
</div>
<style>
 .reconstruction-choice{width:100%;min-width:0}.tiles,.buttons{display:flex;flex-wrap:wrap;gap:7px;margin:8px 0}.reconstruction-choice p{font-size:13px;line-height:1.5;margin:6px 0}.buttons button{box-sizing:border-box;min-width:92px;height:34px;padding:4px 12px;border:1px solid #aaa17c;border-radius:5px;background:#f5edce;font:600 12px/20px system-ui;color:#435646;cursor:pointer}.buttons .primary{background:#347686;border-color:#286270;color:white}.buttons button:disabled{opacity:.45;cursor:default}.placement-order{min-height:20px;color:#667653}
</style>
