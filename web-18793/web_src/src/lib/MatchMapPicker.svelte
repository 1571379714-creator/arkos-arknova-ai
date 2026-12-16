<script lang="ts">
 import MapBoard from './MapBoard.svelte';
 import type {MapDefinition} from './map-types';
 export let catalog:MapDefinition[]=[];
 export let capacity=2;
 export let mode='chosen';
 export let maps=['0','0','0','0'];
 export let pool=['0','A'];
 export let duplicates=true;
 let open=false;let seat=0;let group='all';let focus='0';
 const groups=[['all','全部'],['simple','0 / A'],['base','1–8'],['alternative','替代地图'],['packs','地图包']];
 const belongs=(id:string,g:string)=>g==='all'||(g==='simple'?['0','A'].includes(id):g==='base'?/^[1-8]$/.test(id):g==='alternative'?/^[1-8]a$/.test(id):/^(9|1[0-4]|T1)$/.test(id));
 $: visible=[...catalog].filter(m=>belongs(m.id,group)).sort((a,b)=>a.id.localeCompare(b.id,undefined,{numeric:true}));
 $: selected=catalog.find(m=>m.id===focus);
 $: if(seat>=capacity)seat=0;
 function pick(id:string){focus=id;if(mode==='chosen'){maps[seat]=id;open=false}else pool=pool.includes(id)?pool.filter(m=>m!==id):[...pool,id]}
 function edit(i:number){seat=i;focus=maps[i];open=true}
</script>
<div class="map-picker" aria-label="对局地图选择">
 {#if mode==='chosen'}
 <div class="seats">{#each Array(capacity) as _,i}<button class="seat" aria-label={`更换第${i+1}席地图`} on:click={()=>edit(i)}><span>第 {i+1} 席</span><b>{maps[i]}</b><strong>{catalog.find(m=>m.id===maps[i])?.nameZh||'地图 '+maps[i]}</strong><small>更换</small></button>{/each}</div>
 {:else}
 <div class="pool-summary"><span>已选 <b>{pool.length}</b> 张候选地图</span><button on:click={()=>open=!open}>{open?'收起地图池':'选择随机地图池'}</button></div>
 <div class="pool-tags">{#each pool as id}<span>{id}</span>{/each}</div>
 <label class="duplicate"><input type="checkbox" bind:checked={duplicates}/>允许多席分到同一张地图</label>
 {#if !pool.length||!duplicates&&pool.length<capacity}<p role="status">请选择至少 {duplicates?1:capacity} 张候选地图。</p>{/if}
 {/if}
 {#if open}<div class="gallery">
 <div class="gallery-head"><b>{mode==='chosen'?`为第 ${seat+1} 席选地图`:'选择随机地图池'}</b><button on:click={()=>open=false}>收起</button></div>
 <div class="groups">{#each groups as g}<button aria-pressed={group===g[0]} on:click={()=>group=g[0]}>{g[1]}</button>{/each}</div>
 {#if mode==='random'}<div class="pool-tools"><button on:click={()=>pool=[...new Set([...pool,...visible.map(m=>m.id)])]}>加入本组</button><button on:click={()=>pool=pool.filter(id=>!belongs(id,group))}>移除本组</button></div>{/if}
 <div class="tiles">{#each visible as map}<button class="map-tile" aria-label={`选择地图 ${map.id} ${map.nameZh}`} aria-pressed={mode==='chosen'?maps[seat]===map.id:pool.includes(map.id)} on:mouseenter={()=>focus=map.id} on:focus={()=>focus=map.id} on:click={()=>pick(map.id)}><div class="mini"><MapBoard {map} compact/></div><span><b>{map.id}</b><strong>{map.nameZh}</strong></span></button>{/each}</div>
 {#if selected}<div class="map-description"><b>{selected.id} · {selected.nameZh}</b><p>{selected.mapSpecialAbility?.summaryZh||selected.mechanismSummaryZh}</p><a href={`/setup?map=${selected.id}`} target="_blank" rel="noreferrer">查看地图与详细规则</a></div>{/if}
 </div>{/if}
</div>
<style>
 .map-picker{font-size:13px}.seats{display:grid;gap:7px}.seat{display:grid;grid-template-columns:48px 32px 1fr 28px;gap:8px;align-items:center;width:100%;height:48px;text-align:left}.seat strong{font-size:13px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}.seat b{font-size:18px;color:#276765}.seat small{font-size:11px;color:#6b765e}button{box-sizing:border-box;border:1px solid #a9b493;border-radius:5px;background:#f8f5e7;color:#365246;padding:6px 9px;cursor:pointer;font:inherit}button[aria-pressed=true]{background:#d6e2c7;border-color:#447b66;box-shadow:inset 0 0 0 1px #447b66}.pool-summary,.gallery-head,.pool-tools{display:flex;gap:8px;align-items:center;justify-content:space-between}.pool-tags{display:flex;gap:4px;flex-wrap:wrap;margin:8px 0}.pool-tags span{min-width:22px;padding:3px;background:#e0e6cb;border-radius:3px;text-align:center}.duplicate{display:flex;gap:7px;align-items:center;font-size:12px}.duplicate input{width:16px;height:16px}.gallery{margin-top:10px;padding:10px;background:#e8ead8;border:1px solid #b8c09f;border-radius:6px}.gallery-head button{height:30px}.groups{display:flex;gap:4px;flex-wrap:wrap;margin:10px 0}.groups button,.pool-tools button{font-size:11px;height:30px;padding:4px 7px}.pool-tools{justify-content:flex-start;margin-bottom:8px}.tiles{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:7px}.map-tile{height:130px;min-width:0;padding:4px;display:flex;flex-direction:column;gap:4px;overflow:hidden}.mini{width:100%;height:94px;pointer-events:none}.mini :global(svg){height:94px;max-width:100%}.map-tile>span{display:flex;align-items:center;gap:5px;height:22px;min-width:0}.map-tile b{font-size:14px;flex-shrink:0}.map-tile strong{font-size:11px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}.map-description{margin-top:10px;font-size:12px;line-height:1.65}.map-description p{margin:5px 0}.map-description a{color:#326964}.map-picker p[role=status]{color:#97402f}
 @media(max-width:450px){.tiles{grid-template-columns:repeat(2,minmax(0,1fr))}}
</style>
