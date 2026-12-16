<script lang="ts">
 import {onMount} from 'svelte';
 import {visualStyle,setVisualStyle,initializeVisualStyle} from './visual-style';
 onMount(initializeVisualStyle);
</script>

<div class="visual-style-switch" role="group" aria-label="卡面样式">
 <span>卡面</span>
 <button type="button" aria-pressed={$visualStyle==='original'} on:click={()=>setVisualStyle('original')}>自绘</button>
 <button type="button" aria-pressed={$visualStyle==='reference'} on:click={()=>setVisualStyle('reference')}>参考站</button>
</div>

<style>
 .visual-style-switch{display:inline-flex;align-items:center;flex-shrink:0;gap:2px;white-space:nowrap;font-size:11px;line-height:1.2;color:inherit}
 .visual-style-switch span{margin-right:4px;opacity:.7}
 .visual-style-switch button{min-height:26px;padding:4px 7px;margin:0;border:1px solid transparent;border-radius:4px;background:transparent;color:inherit;font:inherit;cursor:pointer}
 .visual-style-switch button[aria-pressed="true"]{border-color:#729078;background:#e3ede3;color:#244732;font-weight:700}
 .visual-style-switch button:hover{background:#e3ede3;color:#244732}
 .visual-style-switch button:focus-visible{outline:2px solid #46775a;outline-offset:2px}
</style>
