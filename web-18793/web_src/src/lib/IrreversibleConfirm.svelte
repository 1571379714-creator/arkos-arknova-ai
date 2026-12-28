<script lang="ts">
 import {onMount} from 'svelte';
 import {locale,t,trServer} from './i18n';
 export let reason='';export let onanswer:(proceed:boolean)=>void=()=>{};
 let dialog:HTMLDialogElement;
 onMount(()=>{dialog.showModal();return()=>dialog.close()});
</script>
<dialog bind:this={dialog} on:cancel={e=>{e.preventDefault();onanswer(false)}} aria-labelledby="irreversible-title" aria-describedby="irreversible-reason">
 <h2 id="irreversible-title">{t($locale,'确认不可撤回的操作','Confirm Irreversible Action')}</h2>
 <p id="irreversible-reason">{trServer(reason,$locale)}</p>
 <div><button class="cancel" on:click={()=>onanswer(false)}>{t($locale,'返回检查','Cancel')}</button><button class="proceed" on:click={()=>onanswer(true)}>{t($locale,'确认执行','Confirm')}</button></div>
</dialog>
<style>
 dialog{box-sizing:border-box;width:390px;max-width:90vw;padding:22px;border:1px solid #b3bbaa;border-radius:9px;background:#f8f7ee;color:#354c40;box-shadow:0 15px 60px #17231c55;font:14px/1.7 Arial,'Microsoft YaHei',sans-serif}dialog::backdrop{background:#16251c66}h2{font-size:17px;margin:0 0 10px}p{margin:0 0 20px}div{display:flex;justify-content:flex-end;gap:9px}button{height:36px;padding:0 15px;border:1px solid #b5c1b0;border-radius:5px;background:#eff2e8;color:#3d5849;font:13px Arial,'Microsoft YaHei',sans-serif;cursor:pointer}.proceed{background:#467967;border-color:#467967;color:white}button:focus-visible{outline:2px solid #446d5a;outline-offset:3px}
</style>
