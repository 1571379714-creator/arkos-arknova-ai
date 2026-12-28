<script lang="ts">
 import {onMount} from 'svelte';
 import type {UndoStatus} from './types';
 import {locale,t,trServer} from './i18n';
 export let status:UndoStatus|undefined;
 export let disabled=false;
 export let confirmTurn=true;
 export let onundo:(mode:string)=>void=()=>{};
 let mode='both';
 onMount(()=>{mode=localStorage.getItem('arknova-undo-buttons')||'both';confirmTurn=localStorage.getItem('arknova-turn-confirm')!=='off'});
 function setMode(value:string){mode=value;localStorage.setItem('arknova-undo-buttons',value)}
 function setConfirm(){localStorage.setItem('arknova-turn-confirm',confirmTurn?'on':'off')}
</script>
<div class="undo-controls" aria-label={t($locale,'撤回与回合确认','Undo & Turn Confirm')}>
 {#if status?.objectiveOnly||mode!=='restart'}<button class="undo-step" disabled={disabled||!status?.canUndo} title={status?.canUndo?t($locale,'退回刚才的可逆操作','Undo last reversible step'):trServer(status?.reason,$locale)||t($locale,'暂无可撤回步骤','Nothing to undo')} on:click={()=>onundo('step')}><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M8 4 3 9l5 5M4 9h10a6 6 0 0 1 0 12h-2"/></svg>{status?.objectiveOnly?t($locale,'重选终局计分卡牌','Repick Final Scoring'):t($locale,'撤回上一步','Undo Step')}</button>{/if}
 {#if !status?.objectiveOnly&&mode!=='step'}<button disabled={disabled||!status?.canRestart} title={t($locale,'回到本回合最近的信息或交接边界之后；已经揭示的信息不会被隐藏','Reset to latest information boundary in this turn')} on:click={()=>onundo('turn')}><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 3v6h6M4 9a9 9 0 1 1-1 7"/></svg>{t($locale,'重置可撤回部分','Reset Turn')}</button>{/if}
 <details class="undo-settings"><summary aria-label={t($locale,'撤回显示设置','Undo Settings')}><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M3 5h18M3 12h18M3 19h18M8 2v6M16 9v6M10 16v6"/></svg></summary><div><b>{t($locale,'撤回按钮','Undo Buttons')}</b>{#each [{value:'both',label:t($locale,'同时显示两个按钮','Show both buttons')},{value:'restart',label:t($locale,'只显示重置','Reset only')},{value:'step',label:t($locale,'只显示上一步','Step undo only')}] as item}<label><input type="radio" name="undo-buttons" checked={mode===item.value} on:change={()=>setMode(item.value)}/>{item.label}</label>{/each}<label class="confirmation"><input type="checkbox" bind:checked={confirmTurn} on:change={setConfirm}/>{t($locale,'回合结束前确认','Confirm before ending turn')}</label><p class="settings-help">{t($locale,'从下一次行动开始生效。','Takes effect on your next action.')}</p></div></details>
</div>
<style>
 .undo-controls{display:flex;gap:5px;align-items:center;flex-wrap:wrap;max-width:100%;min-width:0}.undo-controls button{display:inline-flex;align-items:center;justify-content:center;gap:5px;height:32px;min-width:113px;padding:3px 9px;border:1px solid #a69970;border-radius:4px;background:#f7f0d8;color:#38544f;font-size:12px;font-weight:700;white-space:nowrap}.undo-controls button:disabled{opacity:.48;cursor:default}.undo-controls button:not(:disabled):hover{background:#e2eaca;border-color:#627d6a}svg{width:19px;height:19px;fill:none;stroke:currentColor;stroke-width:1.8;stroke-linecap:round;stroke-linejoin:round;flex:none}.undo-settings{position:relative}.undo-settings summary{display:flex;align-items:center;justify-content:center;width:32px;height:32px;cursor:pointer;color:#4a6661;list-style:none}.undo-settings>div{position:absolute;right:0;top:35px;z-index:50;min-width:228px;max-width:calc(100vw - 20px);padding:13px;background:#fffaf0;color:#39463d;border:1px solid #aaa07f;border-radius:6px;box-shadow:0 6px 20px #30251938}.undo-settings label{display:flex;align-items:center;gap:8px;padding:6px 0;font-size:13px;white-space:nowrap}.undo-settings input{width:15px;height:15px;margin:0;accent-color:#527b70}.confirmation{border-top:1px solid #ddd3b2;margin-top:6px}.undo-settings .settings-help{margin:0;font-size:11px;color:#747363}
 @media(max-width:740px){.undo-controls{width:100%}.undo-controls button{min-width:0;flex:1 1 auto;height:32px;padding:2px 8px;font-size:11.5px}.undo-settings>div{right:0;left:auto;max-width:min(260px,calc(100vw - 20px))}}
</style>
