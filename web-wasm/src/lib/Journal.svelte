<script lang="ts">
 import TableCard from './TableCard.svelte';import type {ReferenceCard} from './reference-types';
 export let resolveCard:(id:string)=>ReferenceCard|undefined=()=>undefined;
 const publicIds=(message:string)=>message.match(/狩猎公开翻牌 \[([^\]]*)\]/)?.[1].split(/\s+/).filter(Boolean)||[];
 import type {JournalEntry} from './types';
 export let entries:JournalEntry[]|undefined=undefined;
 export let messages:string[]=[];
 $: rows=(entries ?? messages.map((message,index)=>({id:`legacy:${index}`,seq:0,message,undone:false}))).filter(row=>row.message!=='已撤回上一步，原记录保留并标记为已撤回。');
</script>

<ol class="settlement-journal" aria-label="结算记录" aria-live="polite" aria-relevant="additions text">
 {#each [...rows].reverse() as entry (entry.id)}
  <li class:undone={entry.undone} data-seq={entry.seq}>
   {#if entry.undone}<del>{entry.message}</del><span class="undo-label">已撤回</span>{:else}{entry.message}{/if}
   {#if publicIds(entry.message).length}<div class="journal-public-cards">{#each publicIds(entry.message) as id}{#if resolveCard(id)}<TableCard card={resolveCard(id)!}/>{/if}{/each}</div>{/if}
  </li>
 {:else}
  <li class="empty">操作后将在这里显示结算记录</li>
 {/each}
</ol>

<style>
 .journal-public-cards{display:flex;gap:5px;overflow-x:auto;padding:5px 0}.journal-public-cards :global(.table-card){flex:none;--card-width:128px;--card-height:210px}

 .settlement-journal{list-style:none;margin:0;padding:0;overflow-wrap:anywhere}
 .settlement-journal li{padding:7px 0;border-bottom:1px solid #687b6524;font-size:12px;line-height:1.6}
 .settlement-journal li.undone{color:#af302a}
 del{text-decoration:line-through;text-decoration-thickness:1px}
 .undo-label{display:inline-block;margin-left:6px;padding:0 4px;border:1px solid currentColor;border-radius:3px;font-size:10px;text-decoration:none}
 .empty{color:#657164}
</style>
