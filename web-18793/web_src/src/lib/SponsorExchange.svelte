<script lang="ts">
 import GameIcon from './GameIcon.svelte';
 import {locale,t} from './i18n';
 export let before=true;export let upgraded=false;export let money=0;export let x=0;export let disabled=false;
 export let onexchange:(choice:string)=>void=()=>{};
 $: exchanges=[
  {id:'xToMoney',from:'x',cost:1,to:'money',gain:5,label:t($locale,'1枚X换5钱币','1 X -> 5 Money'),ii:false},
  {id:'moneyToX',from:'money',cost:5,to:'x',gain:1,label:t($locale,'5钱币换1枚X','5 Money -> 1 X'),ii:false},
  {id:'xToReputation',from:'x',cost:1,to:'reputation',gain:1,label:t($locale,'1枚X换1声望','1 X -> 1 Rep'),ii:true},
  {id:'moneyToReputation',from:'money',cost:5,to:'reputation',gain:1,label:t($locale,'5钱币换1声望','5 Money -> 1 Rep'),ii:true}
 ];
</script>
<div class="sponsor-exchange">
 <div class="exchange-heading"><GameIcon kind="sponsors" size={34}/><span><strong>{t($locale,`赞助商1 · ${before?'行动前':'行动后'}兑换`,`Sponsors 1 · ${before?'Before':'After'} Action Trade`)}</strong><small>{t($locale,`本次执行限一次 · ${upgraded?'II':'I'} 面`,`Once per action · Side ${upgraded?'II':'I'}`)}</small></span><b>{before?'①':'③'}</b></div>
 <div class="exchange-options">
  {#each exchanges.filter(e=>upgraded||!e.ii) as e}
   <button aria-label={e.label} disabled={disabled||(e.from==='x'?x<e.cost:money<e.cost)} on:click={()=>onexchange(e.id)}>
    <span class="exchange-recipe"><i>{e.cost}</i><GameIcon kind={e.from} size={26}/><svg viewBox="0 0 30 18" aria-hidden="true"><path d="M2 9h24M19 2l7 7-7 7"/></svg><i>{e.gain}</i><GameIcon kind={e.to} size={26}/></span>
    <span>{e.label}</span>
   </button>
  {/each}
 </div>
 <p>{before?t($locale,'主行动的强度已经锁定。兑换的钱与声望可用于随后出牌；新X不能回补本次强度。','Action strength is locked. Gained money/rep can be used now; new X cannot boost this action.'):t($locale,'主行动的即时收益已经结算，行动卡还未滑动。现在可用刚获得的资源兑换。','Immediate rewards settled. You may trade using newly gained resources.')}</p>
 <button class="exchange-skip" disabled={disabled} on:click={()=>onexchange('skip')}>{before?t($locale,'保留兑换，继续主行动','Defer Trade, Continue Action'):t($locale,'跳过兑换，完成行动','Skip Trade & Finish')}</button>
</div>
<style>
 .sponsor-exchange{box-sizing:border-box;width:100%;padding:12px;border:1px solid #789897;border-radius:9px;background:linear-gradient(125deg,#f6f1d9,#e5f1e8);box-shadow:0 3px 8px #243e3918;color:#234b46}
 .exchange-heading{display:flex;align-items:center;gap:8px;margin-bottom:10px}.exchange-heading span{display:flex;flex:1;flex-direction:column;gap:3px}.exchange-heading strong{font-size:14px}.exchange-heading small{font-size:11px;color:#586f66}.exchange-heading>b{font-size:26px;color:#789787}
 .exchange-options{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:7px}.exchange-options button{box-sizing:border-box;width:100%;height:68px;padding:6px 3px;display:flex;align-items:center;justify-content:center;flex-direction:column;gap:4px;background:linear-gradient(#fffcef,#ece8d3);border:1px solid #b4b18b;border-radius:6px;color:#354f46;box-shadow:0 2px 0 #b4b18b;font-size:12px;cursor:pointer}.exchange-options button:hover:not(:disabled){border-color:#346960;background:#fffef5}.exchange-options button:disabled{opacity:.44;cursor:default;box-shadow:none}.exchange-recipe{display:flex;align-items:center;justify-content:center;gap:3px;height:28px}.exchange-recipe i{font-style:normal;font-size:16px;font-weight:750}.exchange-recipe svg{width:21px;height:15px;margin:0 3px;fill:none;stroke:#5d796b;stroke-width:2.5;stroke-linecap:round;stroke-linejoin:round}
 p{font-size:11px;line-height:1.55;margin:10px 0 8px;min-height:34px}.exchange-skip{height:34px;width:100%;font-size:12px;color:#fff;background:#356c65;border:1px solid #28564f;border-radius:5px;cursor:pointer}.exchange-skip:disabled{opacity:.5}
 @media(min-width:760px){.sponsor-exchange{display:grid;grid-template-columns:210px minmax(0,1fr);grid-template-areas:'heading options' 'note options' 'skip options';gap:5px 15px;align-items:center}.exchange-heading{grid-area:heading;margin:0}.exchange-options{grid-area:options}.sponsor-exchange p{grid-area:note;margin:0;font-size:11px;line-height:16px}.exchange-skip{grid-area:skip}.exchange-heading strong{font-size:13px}.exchange-heading>b{font-size:20px}}
 @media(min-width:1200px){.exchange-options{grid-template-columns:repeat(4,minmax(0,1fr))}.exchange-options button{height:86px;gap:8px}.exchange-recipe{gap:4px}}
</style>
