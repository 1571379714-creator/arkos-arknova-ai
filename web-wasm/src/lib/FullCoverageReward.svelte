<script lang="ts">
  import GameIcon from './GameIcon.svelte';
  import {effectText, type MapDefinition} from './map-types';

  export let map: MapDefinition | null | undefined;
  $: reward = map?.fullCoverageReward;
  $: effects = reward?.disabled ? [] : reward?.effects || [];
</script>

{#if effects.length}
  <div class="full-coverage-reward" aria-label={'满园奖励：'+effects.map(effectText).join('，')} title={reward?.noteZh || '覆盖所有可建造地块时获得；包含需要建造Ⅱ的地块。'}>
    <span>满园奖励</span>
    {#each effects as effect}
      {#if effect.op === 'gain' && effect.resource}
        <span class="reward-value"><GameIcon kind={effect.resource} size={17}/><b>+{effect.count}</b></span>
      {:else}
        <span>{effectText(effect)}</span>
      {/if}
    {/each}
  </div>
{:else if map}
  <div class="full-coverage-reward no-full-coverage" aria-label="无满园奖励" title={reward?.noteZh || '此地图没有全图铺满奖励。'}>无满园奖励</div>
{/if}

<style>
  .full-coverage-reward{display:flex;align-items:center;justify-content:center;flex-wrap:wrap;gap:3px 5px;max-width:100%;min-height:20px;font-size:11px;line-height:20px;color:#4b554a}
  .reward-value{display:inline-flex;align-items:center;gap:2px;white-space:nowrap}
  .reward-value b{font-size:12px;font-variant-numeric:tabular-nums;color:#744d32}
</style>
