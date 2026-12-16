<script lang="ts">
 import {materialIcon,materialIconUrl} from './material-icons';
 export let kind='appeal';export let value:string|number=0;export let title='';
 $: art=materialIcon('bonus_'+kind);
</script>
<span class="reward-badge" class:reputation={kind==='reputation'} {title} aria-label={`${title} ${value}`}>
 {#if art}<svg viewBox={`0 0 ${art.width} ${art.height}`} aria-hidden="true"><svg viewBox={`${art.x} ${art.y} ${art.width} ${art.height}`} width={art.width} height={art.height}><image href={materialIconUrl(art.file)} width={art.sheetWidth} height={art.sheetHeight}/></svg></svg>{/if}
 <b>{value}</b>
</span>
<style>.reward-badge{position:relative;display:inline-grid;place-items:center;width:21px;height:24px;flex:none;font:700 12px/1 var(--reference-number-font,Arial);color:#252522}.reward-badge svg{position:absolute;inset:0;width:100%;height:100%;overflow:hidden}.reward-badge b{position:relative;margin-top:7px;text-shadow:0 1px 1px #fff8;font-size:inherit}.reward-badge.reputation{color:#fff}.reputation b{text-shadow:0 1px 2px #000}</style>
