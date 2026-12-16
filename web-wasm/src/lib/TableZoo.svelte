<script lang="ts">
 export let building=false;export let rotation=0;export let flip=false;export let size=3;
 let hover:{q:number;r:number}|null=null;
 // Deliberately a labelled visual fixture, not an invented rules-compatible map.
 const cells=Array.from({length:8},(_,r)=>Array.from({length:r%2?8:9},(_,col)=>({q:col-Math.floor(r/2),r,col}))).flat();
 const water=new Set(['5,3','6,3','5,4','4,4','4,5','3,5']);const rock=new Set(['1,0','2,0','0,1','0,2','0,3','7,6']);
 const bonus:Record<string,string>={'0,0':'X','4,1':'▤','7,1':'₳5','2,2':'Ⅱ','6,5':'X','1,6':'♧','4,7':'₳5','7,4':'Ⅱ'};
 const x=(q:number,r:number)=>56+q*52+r*26;const y=(r:number)=>44+r*45;
 const poly=(q:number,r:number)=>Array.from({length:6},(_,i)=>{const a=(i*60-30)*Math.PI/180;return `${x(q,r)+29*Math.cos(a)},${y(r)+29*Math.sin(a)}`}).join(' ');
 const shapes:Record<number,{q:number;r:number}[]>={1:[{q:0,r:0}],2:[{q:0,r:0},{q:1,r:0}],3:[{q:0,r:0},{q:1,r:0},{q:0,r:1}],4:[{q:0,r:0},{q:1,r:0},{q:0,r:1},{q:1,r:1}],5:[{q:0,r:0},{q:1,r:0},{q:0,r:1},{q:1,r:1},{q:2,r:0}]};
 $: preview=hover&&building?(shapes[size]||shapes[3]).map(c=>{let {q,r}=c;if(flip)[q,r]=[r,q];for(let i=0;i<rotation;i++)[q,r]=[-r,q+r];return {q:q+hover!.q,r:r+hover!.r}}):[];
 const terrain=(col:number,r:number)=>water.has(`${col},${r}`)?'water':rock.has(`${col},${r}`)?'rock':'land';
 const previewHas=(q:number,r:number)=>preview.some(c=>c.q===q&&c.r===r);
</script>
<svg viewBox="0 0 540 404" role="img" aria-label="BGA 风格动物园布局预览，地图规则尚待核验" class="table-zoo">
 <defs>
  <pattern id="table-grass" width="37" height="29" patternUnits="userSpaceOnUse"><rect width="37" height="29" fill="#86a347"/><path d="M3 12l3-6m-2 8 5-3M22 23l2-7m0 8 4-2M32 5l-2 5" stroke="#60853c" stroke-width="2" opacity=".7"/></pattern>
  <pattern id="table-sand" width="38" height="31" patternUnits="userSpaceOnUse"><rect width="38" height="31" fill="#d3c58c"/><path d="M2 6h4m18 15h6m-7 7h2M9 25h3" stroke="#c0af6b"/><path d="M5 14l2-3m1 4 3-2M29 5l2-3m0 5 4-1" stroke="#9eb26d" stroke-width="2" opacity=".7"/></pattern>
  <pattern id="table-water" width="25" height="17" patternUnits="userSpaceOnUse"><rect width="25" height="17" fill="#73b8c7"/><path d="M0 5q6 4 12 0t13 0M5 14q6 3 14-1" stroke="#b4d6d0" fill="none" opacity=".7"/></pattern>
 </defs>
 <rect x="7" y="7" width="526" height="390" rx="7" fill="url(#table-grass)" stroke="#dfd7aa" stroke-width="8"/>
 {#each cells as cell}
  {@const t=terrain(cell.col,cell.r)}
  <g role="button" tabindex="0" aria-label={`地图格 ${cell.col+1}-${cell.r+1}${t==='water'?' 水域':t==='rock'?' 岩石':''}`} on:mouseenter={()=>hover=cell} on:focus={()=>hover=cell} on:click={()=>hover=cell} on:keydown={e=>{if(e.key==='Enter')hover=cell}}>
   <polygon points={poly(cell.q,cell.r)} fill={t==='water'?'url(#table-water)':t==='rock'?'#949884':'url(#table-sand)'} stroke="#e5daa9" stroke-width="2"/>
   {#if t==='rock'}<path d={`M${x(cell.q,cell.r)-22} ${y(cell.r)+12}l10-31 16 4 20 26-14 10-15-4Z`} fill="#aeb1a0" stroke="#858b7e" stroke-width="1.5"/><path d={`M${x(cell.q,cell.r)-12} ${y(cell.r)-19}l8 29 10-5 4-20`} fill="#d4d3bd"/>{/if}
   {#if bonus[`${cell.col},${cell.r}`]}<g><path d={`M${x(cell.q,cell.r)} ${y(cell.r)-15}l14 8v17l-14 7-14-7v-17Z`} fill={bonus[`${cell.col},${cell.r}`]==='Ⅱ'?'#b573a1':'#f1d75f'} stroke="#faf2c7" stroke-width="2"/><text x={x(cell.q,cell.r)} y={y(cell.r)+6} text-anchor="middle" font-size="13" fill="#252926" font-weight="bold">{bonus[`${cell.col},${cell.r}`]}</text></g>{/if}
   {#if previewHas(cell.q,cell.r)}<polygon points={poly(cell.q,cell.r)} fill={t==='land'?'#b99b65':'#a83d31'} fill-opacity=".8" stroke="#ffef83" stroke-width="3"/><text x={x(cell.q,cell.r)} y={y(cell.r)+5} text-anchor="middle" font-size="20" fill="#fff6bb">{t==='land'?'⌂':'×'}</text>{/if}
  </g>
 {/each}
 <text x="271" y="391" text-anchor="middle" font-size="9" font-weight="bold" fill="#465b32">布局预览 · 非正式地图 · 原版地图逐格验收后启用</text>
</svg>
<style>.table-zoo{width:100%;display:block}.table-zoo [role=button]{cursor:pointer;outline:none}.table-zoo [role=button]:focus polygon:first-child{stroke:#fff59f;stroke-width:4}</style>
