<script lang="ts">
 import TableCard from './TableCard.svelte';import {cardFaceLines} from './card-face';import {cardHover} from './card-hover';import type {ReferenceCard} from './reference-types';
 import {locale,t,cardNameL,trServer} from './i18n';
 export let resolveCard:(id:string)=>ReferenceCard|undefined=()=>undefined;
 export let oninspect:(card:ReferenceCard)=>void=()=>{};
 const publicIds=(message:string)=>message.match(/狩猎公开翻牌 \[([^\]]*)\]/)?.[1].split(/\s+/).filter(Boolean)||[];
 const tagCardIds=(message:string)=>[...new Set([...message.matchAll(/#(\d{3})\b/g)].map(m=>m[1]))];
 const cardBrief=(card:ReferenceCard,loc:'zh'|'en')=>{
  const f=card.facts as Record<string,any>;
  const head=card.kind==='animal'?t(loc,`${f.cost??0}费/${f.size??0}格`,`$${f.cost??0}/S${f.size??0}`):card.kind==='sponsor'?t(loc,`赞助Lv${f.level??0}`,`Sp Lv${f.level??0}`):card.kind==='endgame'?t(loc,'终局卡','Endgame'):t(loc,'项目','Project');
  const lines=cardFaceLines(card,loc).map(l=>l.text).filter(Boolean).slice(0,2).join(loc==='en'?'; ':'；');
  return lines?`${head} · ${lines}`:head;
 };
 import type {JournalEntry} from './types';
 export let entries:JournalEntry[]|undefined=undefined;
 export let messages:string[]=[];
 let filter:'all'|'key'|'cards'='all';
 $: rows=(entries ?? messages.map((message,index)=>({id:`legacy:${index}`,seq:0,message,undone:false}))).filter(row=>row.message!=='已撤回上一步，原记录保留并标记为已撤回。');
 $: filteredRows=rows.filter(row=>{
  if(filter==='all')return true;
  if(filter==='cards')return /弃置|翻牌|拿取|精选|抽牌|入手|狩猎|蛙潜|终局计分卡/.test(row.message);
  return /打出|建造|支持|升级|领取|弃置|离园|翻牌|终局|精选|捐赠/.test(row.message)&&!/^0*\d+ · [^\s]+ 结束/.test(row.message);
 });
</script>

<div class="journal-filters" role="group" aria-label={t($locale,'记录筛选','Log Filters')}>
 <button class:active={filter==='all'} aria-pressed={filter==='all'} on:click={()=>filter='all'}>{t($locale,`全部 (${rows.length})`,`All (${rows.length})`)}</button>
 <button class:active={filter==='key'} aria-pressed={filter==='key'} on:click={()=>filter='key'}>{t($locale,'关键行动','Key Actions')}</button>
 <button class:active={filter==='cards'} aria-pressed={filter==='cards'} on:click={()=>filter='cards'}>{t($locale,'弃牌与拿牌','Cards')}</button>
</div>
<ol class="settlement-journal" aria-label={t($locale,'结算记录','Action Log')} aria-live="polite" aria-relevant="additions text">
 {#each [...filteredRows].reverse() as entry (entry.id)}
  {@const ids=tagCardIds(entry.message)}
  {@const isDiscard=entry.message.includes('弃置')}
  {@const isFinalTrigger=/触发终局|双轨相遇/.test(entry.message)}
  <li class:undone={entry.undone} class:discard-entry={isDiscard&&!entry.undone&&!isFinalTrigger} class:final-trigger-entry={isFinalTrigger&&!entry.undone} data-seq={entry.seq}>
   {#if entry.undone}<del>{trServer(entry.message,$locale)}</del><span class="undo-label">{t($locale,'已撤回','Undone')}</span>{:else}{trServer(entry.message,$locale)}{/if}
   {#if ids.length}
    <div class="journal-card-pills">
     {#each ids as id}
      {@const card=resolveCard(id)}
      {#if card}
       <button type="button" class="journal-card-pill" class:discard-pill={isDiscard} use:cardHover={card} on:click={()=>oninspect(card)}>
        <b>#{card.id} {cardNameL(card,$locale)}</b>
        {#if isDiscard}<small>{cardBrief(card,$locale)}</small>{/if}
       </button>
      {/if}
     {/each}
    </div>
   {/if}
   {#if publicIds(entry.message).length}<div class="journal-public-cards">{#each publicIds(entry.message) as id}{#if resolveCard(id)}<TableCard card={resolveCard(id)!} onselect={()=>oninspect(resolveCard(id)!)}/>{/if}{/each}</div>{/if}
  </li>
 {:else}
  <li class="empty">{rows.length?t($locale,'当前筛选条件下暂无记录','No log entries match this filter'):t($locale,'操作后将在这里显示结算记录','Actions will appear here')}</li>
 {/each}
</ol>

<style>
 .journal-filters{display:flex;flex-wrap:wrap;gap:4px;margin:4px 0 6px;min-width:0;max-width:100%}
 .journal-filters button{flex:1 1 auto;min-width:0;min-height:24px;padding:2px 5px;border:1px solid #aeb89f;border-radius:4px;background:#f3f1e2;color:#3d5648;font-size:10.5px;white-space:nowrap;cursor:pointer}
 .journal-filters button.active{background:#346756;border-color:#2a5647;color:#fff;font-weight:700}
 .journal-card-pills{display:flex;flex-wrap:wrap;gap:4px;margin-top:4px}
 .journal-card-pill{display:inline-flex;flex-wrap:wrap;align-items:center;gap:4px;padding:2px 6px;border:1px solid #9db09a;border-radius:4px;background:#f2f5e7;color:#2e4f42;font-size:11px;line-height:1.35;text-align:left;cursor:pointer}
 .journal-card-pill:hover{background:#e3ecd7;border-color:#5b8269}
 .journal-card-pill.discard-pill{background:#faece8;border-color:#cf9a8f;color:#682a21}
 .journal-card-pill.discard-pill:hover{background:#f5dcd5}
 .journal-card-pill small{font-size:10px;opacity:.92}
 li.discard-entry{background:#f9efe966;padding-left:4px;padding-right:4px;border-radius:4px}
 li.final-trigger-entry{background:#fef3c7a6;border-left:3px solid #d97706;padding:6px 7px;border-radius:4px;font-weight:700;color:#7c2d12}
 .journal-public-cards{display:flex;gap:5px;overflow-x:auto;padding:5px 0}.journal-public-cards :global(.table-card){flex:none;--card-width:128px;--card-height:210px}

 .settlement-journal{list-style:none;margin:0;padding:0;overflow-wrap:anywhere}
 .settlement-journal li{padding:7px 0;border-bottom:1px solid #687b6524;font-size:12px;line-height:1.6}
 .settlement-journal li.undone{color:#af302a}
 del{text-decoration:line-through;text-decoration-thickness:1px}
 .undo-label{display:inline-block;margin-left:6px;padding:0 4px;border:1px solid currentColor;border-radius:3px;font-size:10px;text-decoration:none}
 .empty{color:#657164}
</style>
