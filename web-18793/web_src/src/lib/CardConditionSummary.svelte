<script lang="ts">
 import type {CardConditions} from './types';
 import {locale,t,trServer} from './i18n';
 export let condition:CardConditions|undefined=undefined;
 export let setup=false;
</script>

{#if condition||setup}
 <section class="hover-conditions" class:blocked={!!condition?.reasons.length} aria-label={t($locale,'当前出牌条件','Playability check')}>
  <strong>{condition?.context==='project'?t($locale,'保护项目档位','Project tiers'):condition?.context==='preview'?t($locale,'按当前资源检查','Resource preview'):t($locale,'当前出牌条件','Playability check')}</strong>
  {#if condition?.reasons.length}
   <ul>{#each condition.reasons.flatMap(text=>text.split('；')) as reason}<li>{trServer(reason,$locale)}</li>{/each}</ul>
  {:else if condition}
   <p>{t($locale,'目前没有发现缺少的条件。','All visible requirements appear satisfied.')}</p>
  {:else}
   <p>{t($locale,'起手准备结束后显示实时条件。现在可查看下方卡牌条件。','Live playability checks activate after setup. See printed requirements below.')}</p>
  {/if}
 </section>
{/if}

<style>
 .hover-conditions{margin:0 0 12px;padding:8px 10px;border:1px solid #a7ab88;border-radius:5px;background:#e2e8d1;color:#375a49;font-size:13px}
 .hover-conditions.blocked{border-color:#c19a70;background:#f8e6ce;color:#6e3823}
 .hover-conditions ul{margin:4px 0 0;padding-left:20px}
 .hover-conditions p{margin:4px 0 0}
</style>
