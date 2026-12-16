<script lang="ts">
 import GameIcon from './GameIcon.svelte';import {appealIncome,appealIncomeHint,appealIncomeThresholds} from './appeal-income';
 export let appeal=0;export let seat=0;
 let open=false;
</script>
<div class="appeal-income" title={appealIncomeHint(appeal)}>
 <button class="income-toggle" aria-expanded={open} aria-label={'查看魅力票对应收入：'+appealIncomeHint(appeal)} on:click={()=>open=!open}><span>票对应收入</span><b data-motion-key={'income:'+seat} data-motion-value={appealIncome(appeal)}><GameIcon kind="money" size={14}/>{appealIncome(appeal)}</b><small>／休息</small></button>
 {#if open}<div class="income-detail"><p>{appealIncomeHint(appeal)}</p><div class="income-scale">{#each appealIncomeThresholds as n,i}<span class:current={appealIncome(appeal)===i+5}><small>票 ≥{n}</small><b>{i+5} 钱币</b></span>{/each}</div></div>{/if}
</div>
<style>
 .appeal-income{margin:3px 0 5px;color:#4b6551;font:11px/17px Arial,'Microsoft YaHei',sans-serif}.income-toggle{box-sizing:border-box;display:flex;align-items:center;gap:5px;width:100%;height:25px;padding:2px 6px;border:1px solid #cbc7a4;border-radius:4px;background:#f0e9cd;color:inherit;cursor:pointer;font:inherit}.income-toggle>b{display:flex;align-items:center;gap:3px;margin-left:auto;font-size:13px}.income-toggle>small{font-size:10px}.income-detail{padding:6px;background:#fff8e2;border:1px solid #d3c8a7;border-radius:4px}.income-detail p{font:11px/17px Arial,'Microsoft YaHei',sans-serif;margin:0 0 5px}.income-scale{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:3px}.income-scale>span{display:flex;flex-direction:column;align-items:center;background:#eae9d6;border:1px solid transparent;border-radius:3px;padding:2px}.income-scale small{font-size:9px}.income-scale b{font-size:10px}.income-scale .current{border-color:#6f9570;background:#d8e5c3}
</style>
