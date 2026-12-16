<script lang="ts">
 import WorkerToken from './WorkerToken.svelte';
 import {workerReserveSlots,workerRewardBadge} from './worker-reserve';
 import type {MapDefinition} from './map-types';
 export let map:MapDefinition|undefined=undefined;
 export let workers=1;export let seat=0;
 $: slots=workerReserveSlots(map,workers);
</script>

<div class="reserve-workers worker-reward-reserve" aria-label="预备事务员及解锁奖励">
 {#each slots as slot (slot.ordinal)}
 <details class="worker-slot" class:unlocked={slot.unlocked}>
  <summary aria-label={`第${slot.total}名事务员${slot.unlocked?'已解锁':'未解锁'}；对应奖励：${slot.description}`} title={`第${slot.total}名事务员${slot.unlocked?'已解锁':'未解锁'}；解锁奖励：${slot.description}`}>
   <span class="worker-piece" data-motion-key={`reserve:${seat}:slot:${slot.ordinal}`} data-motion-value={slot.unlocked?'unlocked':'reserved'}><WorkerToken {seat} size={23}/></span>
   <span class="worker-ordinal">{slot.total}</span>
   {#if slot.effects.length}<span class="worker-reward-badge">{workerRewardBadge(slot.effects)}</span>{/if}
   {#if slot.unlocked}<span class="worker-unlocked" aria-hidden="true">✓</span>{/if}
  </summary>
  <div class="worker-reward-popover" role="note"><b>第{slot.total}名事务员 · {slot.unlocked?'已解锁':'预备中'}</b><span>解锁奖励：{slot.description}</span>{#if slot.unlocked}<small>勾号表示事务员已解锁，待选奖励仍须在行动栏结算。</small>{/if}</div>
 </details>
 {/each}
</div>

<style>
 .worker-reward-reserve{position:relative;height:43px;min-height:43px;max-height:43px;display:flex;align-items:center;justify-content:center;gap:6px;overflow:visible}
 .worker-slot{position:relative;flex:0 0 30px;width:30px;height:39px;font-size:10px;line-height:13px;color:#3e5a47}
 summary{position:relative;list-style:none;width:30px;height:39px;cursor:pointer;border:1px solid #adab89;border-radius:4px;background:#f6efdc;box-sizing:border-box}
 summary::-webkit-details-marker{display:none}.worker-piece{position:absolute;top:0;left:2px;display:flex}.worker-ordinal{position:absolute;right:1px;top:0;font:8px/10px Arial;color:#60694d}
 .worker-reward-badge{position:absolute;bottom:0;left:0;right:0;text-align:center;font:700 10px/13px Arial,'Microsoft YaHei',sans-serif;background:#f2dfa2;border-top:1px solid #b5a577;color:#4d5338;white-space:nowrap;border-radius:0 0 3px 3px}
 .unlocked .worker-piece{opacity:.25}.unlocked summary{background:#e2ebd9}.worker-unlocked{position:absolute;top:2px;left:9px;color:#376b3d;font:bold 15px/18px Arial}
 .worker-reward-popover{position:absolute;z-index:65;top:42px;left:50%;transform:translateX(-50%);width:210px;box-sizing:border-box;display:grid;gap:6px;padding:9px;border:1px solid #9b986f;border-radius:6px;background:#fbf5e1;box-shadow:0 4px 16px #1f372d44;text-align:center;font-size:11px;line-height:17px}.worker-reward-popover small{font-size:10px;color:#6c7866}
 summary:focus-visible{outline:2px solid #467d70;outline-offset:1px}
</style>
