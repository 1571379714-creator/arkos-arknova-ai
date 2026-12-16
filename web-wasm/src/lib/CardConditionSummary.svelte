<script lang="ts">
 import type {CardConditions} from './types';
 export let condition:CardConditions|undefined=undefined;
 export let setup=false;
</script>

{#if condition||setup}
 <section class="hover-conditions" class:blocked={!!condition?.reasons.length} aria-label="当前出牌条件">
  <strong>{condition?.context==='project'?'保护项目档位':condition?.context==='preview'?'按当前资源检查':'当前出牌条件'}</strong>
  {#if condition?.reasons.length}
   <ul>{#each condition.reasons.flatMap(text=>text.split('；')) as reason}<li>{reason}</li>{/each}</ul>
  {:else if condition}
   <p>目前没有发现缺少的条件。</p>
  {:else}
   <p>起手准备结束后显示实时条件。现在可查看下方卡牌条件。</p>
  {/if}
 </section>
{/if}

<style>
 .hover-conditions{margin:0 0 12px;padding:8px 10px;border:1px solid #a7ab88;border-radius:5px;background:#e2e8d1;color:#375a49;font-size:13px}
 .hover-conditions.blocked{border-color:#c19a70;background:#f8e6ce;color:#6e3823}
 .hover-conditions ul{margin:4px 0 0;padding-left:20px}
 .hover-conditions p{margin:4px 0 0}
</style>
