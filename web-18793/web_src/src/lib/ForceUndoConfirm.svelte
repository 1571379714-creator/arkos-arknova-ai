<script lang="ts">
 import {onMount} from 'svelte';
 import {locale,t} from './i18n';
 export let requiresConsent=false;
 export let stepsReverted=1;
 export let targetSeq=0;
 export let targetTurn=0;
 export let includesOthers=false;
 export let isReplayTarget=false;
 export let onanswer:(proceed:boolean)=>void=()=>{};
 let dialog:HTMLDialogElement;
 onMount(()=>{dialog.showModal();return()=>dialog.close()});
</script>
<dialog bind:this={dialog} on:cancel={e=>{e.preventDefault();onanswer(false)}} aria-labelledby="force-undo-title" aria-describedby="force-undo-desc" data-testid="force-undo-dialog">
 <h2 id="force-undo-title">{requiresConsent?t($locale,'发起强制撤回请求','Request Force Undo'):t($locale,'确认强制撤回','Confirm Force Undo')}</h2>
 <p id="force-undo-desc">
  {#if isReplayTarget}
   {t($locale,`将跨过不可撤回节点，回退至所选回放局面（第 ${targetTurn} 回合 · 事件 #${targetSeq}，共撤回 ${stepsReverted} 步）。`,`Roll back across irreversible checkpoints to the selected replay point (Turn ${targetTurn}, Event #${targetSeq}, reverting ${stepsReverted} step(s)).`)}
  {:else}
   {t($locale,`将跨过不可撤回节点，回退 ${stepsReverted} 步至你的上一步决策前（第 ${targetTurn} 回合 · 事件 #${targetSeq}）。`,`Roll back across irreversible checkpoints by ${stepsReverted} step(s) to before your previous decision (Turn ${targetTurn}, Event #${targetSeq}).`)}
  {/if}
 </p>
 {#if includesOthers}
  <p class="warn">{t($locale,'注意：此撤回将同时回退该节点之后其他玩家／AI 已执行的操作。','Note: This will also revert subsequent moves made by other players / AI after that point.')}</p>
 {/if}
 {#if requiresConsent}
  <p class="note">{t($locale,'当前对局存在真人对手，发起后须等待所有真人对手全部同意才会执行；审批期间 AI 行动将暂停。','Human opponents are present. All human opponents must approve before the rollback executes; bots pause during voting.')}</p>
 {:else}
  <p class="note">{t($locale,'当前对手全为 AI 且非实战考核模式，确认后将立即执行。已翻开的卡牌或随机信息不会消失，且本局将不再计入无辅助考核完赛。','All opponents are AI and Exam mode is off, so this executes immediately. Already revealed information remains seen and disqualifies clean Exam certification.')}</p>
 {/if}
 <div class="actions">
  <button class="cancel" type="button" on:click={()=>onanswer(false)}>{t($locale,'取消','Cancel')}</button>
  <button class="proceed" type="button" data-testid="force-undo-confirm-btn" on:click={()=>onanswer(true)}>{requiresConsent?t($locale,'发起请求','Send Request'):t($locale,'确认强制撤回','Force Undo')}</button>
 </div>
</dialog>
<style>
 dialog{box-sizing:border-box;width:430px;max-width:92vw;padding:22px;border:1px solid #c99d56;border-radius:9px;background:#fbf7eb;color:#354c40;box-shadow:0 15px 60px #17231c55;font:14px/1.65 Arial,'Microsoft YaHei',sans-serif}
 dialog::backdrop{background:#16251c66}
 h2{font-size:17px;margin:0 0 10px;color:#7a4312}
 p{margin:0 0 12px}
 p.warn{padding:7px 10px;border-radius:6px;background:#fbe9dc;border:1px solid #dc9c74;color:#853115;font-size:12.5px;font-weight:600}
 p.note{font-size:12.5px;color:#54675c;margin-bottom:18px}
 .actions{display:flex;justify-content:flex-end;gap:9px}
 button{height:36px;padding:0 15px;border:1px solid #b5c1b0;border-radius:5px;background:#eff2e8;color:#3d5849;font:13px Arial,'Microsoft YaHei',sans-serif;font-weight:700;cursor:pointer}
 .proceed{background:#b45309;border-color:#9a4408;color:#fff}
 .proceed:hover{background:#9a4408}
 button:focus-visible{outline:2px solid #9a4408;outline-offset:3px}
</style>
