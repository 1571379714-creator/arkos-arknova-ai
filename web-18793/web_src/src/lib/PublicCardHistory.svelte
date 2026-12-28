<script lang="ts">
 import TableCard from './TableCard.svelte';import type {ReferenceCard} from './reference-types';
 import {locale,t} from './i18n';
 export let cards:ReferenceCard[]=[];export let room='';export let seq=0;
 let previousRoom='',last='',history:{seq:number;cards:ReferenceCard[]}[]=[];
 $: if(room!==previousRoom){previousRoom=room;history=[];last='';}
 $: fingerprint=JSON.stringify(cards.map(c=>c.id));
 $: if(!cards.length)last='';
 $: if(cards.length&&fingerprint!==last){last=fingerprint;history=[{seq,cards:[...cards]},...history].slice(0,5);}
</script>
{#if history.length}<details class="public-card-history" open={cards.length>0}><summary>{t($locale,`公开翻牌 · 最近 ${history.length} 组`,`Revealed Cards · Last ${history.length}`)}</summary><p>{t($locale,'这里只保留此页面实际收到的公开牌；刷新前及服务未保留的失败翻牌暂无法还原。','Shows recently revealed public cards received by this tab.')}</p>{#each history as group}<div><small>{t($locale,'事件 ','Event ')}{group.seq}{group.seq===seq&&cards.length?t($locale,' · 正在结算',' · Active'):''}</small><div class="cards">{#each group.cards as card}<TableCard {card}/>{/each}</div></div>{/each}</details>{/if}
<style>.public-card-history{padding:8px;border:1px solid #b4bea4;background:#f6f1dc;margin:8px 0;font-size:12px}.public-card-history summary{cursor:pointer;font-weight:bold}.public-card-history p{font-size:11px;color:#667461}.cards{display:flex;overflow:auto;gap:6px;padding:5px 0}.cards :global(.table-card){flex:none;--card-width:142px;--card-height:230px}</style>
