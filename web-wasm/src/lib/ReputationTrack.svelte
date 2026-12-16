<script lang="ts">
 import BonusTile from './BonusTile.svelte';import GameIcon from './GameIcon.svelte';
 export let players:{id:number;name:string;reputation:number}[]=[];
 export let legacyZero=false;
 export let overflowBonus:string|undefined=undefined;export let bonusActive=false;export let onreward:(id:string)=>void=()=>{};
 // Each display column starts at its reputation threshold.
 const groups=legacyZero?[[0,1],[2,3],[4,5,6],[7,8,9],[10,11,12],[13,14,15]]:[[1],[2,3],[4,5,6],[7,8,9],[10,11,12],[13,14,15]];
 const rewards:Record<number,string>={5:'upgrade',8:'worker',10:'cards',11:'conservation',12:'x',13:'cards',14:'conservation',15:'x'};
 const colors=['#bc3b35','#298cc0','#78a149','#d4aa32'];
 const rewardTitle=(n:number)=>n===5?'升级一张行动卡':n===8?'解锁协会事务员':n===10||n===13?'从牌库或声望范围取1张牌':n===11||n===14?'保护点数+1':n===12||n===15?'获得1枚X':'';
</script>
<div class="reputation-board" class:marine-overflow={!!overflowBonus} aria-label="声望轨道">
 <div class="reputation-spaces">{#each groups as numbers,slot}
  <div class="reputation-range" data-slot={slot+1} style={`--steps:${numbers.length}`} title={`第${slot+1}展示位 · 至少${numbers[0]}声望`}>
   {#each numbers as n}<div class="rep-space" class:advanced={n>=10} title={`声望 ${n}`}><b>{n}</b><span>{#each players.filter(p=>p.reputation===n) as p (p.id)}<i data-motion-key={`reputation:player:${p.id}`} data-motion-value={p.reputation} style={`background:${colors[p.id]}`} title={p.name+' · 声望'+n}></i>{/each}</span></div>{/each}
  </div>
 {/each}</div>
 <div class="reputation-bonuses">{#each groups as numbers}
  <div class="bonus-range" style={`--steps:${numbers.length}`}>{#each numbers as n}<div title={rewardTitle(n)}>{#if rewards[n]}<span><GameIcon kind={rewards[n]} size={23}/></span>{/if}</div>{/each}</div>
 {/each}</div>
 <div class="reputation-end" aria-label="15声望之后的奖励" title={overflowBonus?'15后每再获得1声望：领取公共奖励或获得1魅力':overflowBonus===''?'15后每再获得1声望：获得1魅力；公共奖励已领完':'15后每再获得1声望：获得1魅力'}>
  <b>15+</b>
  <div class="end-rewards">
   {#if overflowBonus}<span class="reputation-overflow" data-motion-key="reputation:overflow" data-motion-value={overflowBonus}><BonusTile compact id={overflowBonus} interactive={bonusActive} onclick={()=>onreward(overflowBonus||'')}/></span><span class="reward-or">/</span>{/if}
   <span class="appeal-reward" aria-label="每额外1声望获得1魅力"><GameIcon kind="appeal" size={22}/><strong>1</strong></span>
  </div>
 </div>
</div>
<style>
 .reputation-board{min-height:58px;color:#f9eed1;font:12px Arial,'Microsoft YaHei',sans-serif}
 .reputation-spaces,.reputation-bonuses{display:grid;grid-template-columns:repeat(6,minmax(0,1fr));gap:8px}
 .reputation-spaces{height:29px}.reputation-range,.bonus-range{display:grid;grid-template-columns:repeat(var(--steps),minmax(0,1fr));min-width:0}
 .reputation-range{border-radius:3px;overflow:hidden;box-shadow:0 0 0 1px #ead7a0}
 .rep-space{position:relative;display:grid;place-items:center;border-right:2px solid #d7dbb8;background:#5a9999}.rep-space:last-child{border:0}.rep-space.advanced{background:#a57498}.rep-space b{font-size:12px;line-height:25px}.rep-space>span{position:absolute;inset:3px 0 auto;display:flex;justify-content:center;gap:1px}.rep-space i{height:17px;width:17px;min-width:0;border:1px solid #34423a;border-radius:50%;box-shadow:inset 1px 2px #ffffff66,0 2px #1f473e66}
 .reputation-bonuses{height:27px}.bonus-range>div{display:flex;justify-content:center;align-items:center;min-width:0}.reputation-bonuses span{position:relative;display:flex}.reputation-overflow{display:flex}.reputation-overflow :global(button:not(.taken)){opacity:1}

 /* Reserve the end of display column 6, keeping every range start aligned. */
 .reputation-board{position:relative;--overflow-width:36px}
 .reputation-board.marine-overflow{--overflow-width:64px}
 .reputation-range:last-child,.bonus-range:last-child{box-sizing:border-box;padding-right:calc(var(--overflow-width) + 3px)}
 .reputation-range:last-child{background:#a57498}
 .reputation-end{position:absolute;right:0;top:0;box-sizing:border-box;width:var(--overflow-width);height:56px;display:grid;grid-template-rows:29px 27px;align-items:center;text-align:center;border:0;background:transparent;color:#f9eed1;font-size:11px}
 .reputation-end>b{display:grid;place-items:center;align-self:stretch;font-size:11px;line-height:25px;background:#88728a;border-radius:0 3px 3px 0;box-shadow:inset 1px 0 #ead7a099}
 .end-rewards{display:flex;align-items:center;justify-content:center;gap:2px;min-width:0}
 .reward-or{font-size:11px;color:#efe4c9}
 .appeal-reward{position:relative;display:flex;width:23px;height:25px;align-items:center;justify-content:center}
 .appeal-reward strong{position:absolute;bottom:-1px;right:-1px;padding:0 2px;border-radius:2px;background:#faf1cf;color:#294139;font:bold 9px/11px Arial}
</style>


