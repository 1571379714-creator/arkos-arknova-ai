<script lang="ts">
 import type {LiveCardNumber} from './types';
 export let value:LiveCardNumber;
 export let badge=false;
 export let compact=false;
 $: changed=value.current!==value.printed;
 $: description=`${value.label}：${changed?`印刷 ${value.printed} → 当前 ${value.current}`:value.current}${value.unit==='money'?'钱币':value.unit==='level'?'级':value.unit}${value.sources.length?'；来源：'+value.sources.map(source=>`${source.label}（${source.delta>0?'+':''}${source.delta}）`).join('；'):''}`;
</script>
<span class="live-number" class:changed class:badge class:compact class:reduced={value.current<value.printed} class:increased={value.current>value.printed} title={description} aria-label={description} data-printed={value.printed} data-current={value.current}>
 {#if changed}<del>{value.printed}</del>{/if}<strong>{value.current}</strong>
</span>
<style>
 .live-number{position:relative;display:inline-flex;align-items:baseline;justify-content:center;gap:4px;font-variant-numeric:tabular-nums;white-space:nowrap}
 del{font-size:.58em;font-weight:normal;color:#817666;text-decoration-thickness:1px}
 strong{font-size:inherit;font-weight:bold;line-height:1.1}
 .reduced strong{color:#276c46}.increased strong{color:#ad4933}
 .badge{display:flex;align-items:center;width:100%;height:100%;font-size:17px;line-height:1}
 .badge.changed strong{position:absolute;bottom:3px}.badge.changed del{position:absolute;top:1px;left:4px;font-size:9px;line-height:10px}
 .badge.compact{font-size:12px}.badge.compact.changed strong{bottom:2px}.badge.compact.changed del{font-size:7px;line-height:8px;left:2px;top:0}
</style>
