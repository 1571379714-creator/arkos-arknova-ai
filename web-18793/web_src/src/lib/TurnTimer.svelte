<script lang="ts">
 import {onMount} from 'svelte';
 import {formatTurnElapsed,turnElapsed} from './turn-clock';
 import type {TurnClock} from './turn-clock';
 export let clock:TurnClock|undefined=undefined;
 export let replaying=false;
 let sinceReceipt=0;let receipt=0;let mounted=false;
 $: if(clock){receipt=mounted?performance.now():0;sinceReceipt=0;}
 $: elapsed=formatTurnElapsed(turnElapsed(clock,replaying?0:sinceReceipt));
 onMount(()=>{mounted=true;receipt=performance.now();const interval=setInterval(()=>{sinceReceipt=performance.now()-receipt;},250);return()=>clearInterval(interval);});
</script>

<div class="turn-timer" aria-label="当前回合已用时间" data-turn-clock={clock?.key||''}>
 <span>本回合用时<small>{replaying?'回放':clock?.stoppedAt?'已结束':clock?'计时中':'等待回合开始'}</small></span>
 <strong>{clock?elapsed:'--:--'}</strong>
</div>

<style>
 .turn-timer{display:flex;align-items:center;justify-content:space-between;gap:12px;background:#e9eddf;border:1px solid #a6b59a;border-radius:4px;padding:8px 10px;color:#355747;font:12px/1.3 Arial,'Microsoft YaHei',sans-serif}
 .turn-timer span{display:flex;flex-direction:column;gap:2px;min-width:0}.turn-timer small{font-size:10px;color:#63755c}.turn-timer strong{font-size:23px;font-variant-numeric:tabular-nums;white-space:nowrap}
 @media(max-width:900px){
  :global(div.exercise-shell.bga-layout .table-layout:has([data-turn-clock])){grid-template-areas:'clock' 'players' 'controls' 'zoo' 'middle' 'logs'}
  .turn-timer{grid-area:clock;min-width:0;max-width:100%}
  .turn-timer strong{font-size:20px}
 }
</style>
