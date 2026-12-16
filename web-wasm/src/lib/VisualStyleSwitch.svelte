<script lang="ts">
 import {onMount} from 'svelte';
 import {visualStyle,setVisualStyle,initializeVisualStyle} from './visual-style';
 onMount(initializeVisualStyle);
</script>

<div class="visual-style-switch" role="group" aria-label="卡面样式">
 <span>卡面</span>
 <button type="button" aria-pressed={$visualStyle==='original'} on:click={()=>setVisualStyle('original')}>自绘</button>
 <button type="button" aria-pressed={$visualStyle==='reference'} on:click={()=>setVisualStyle('reference')}>参考站</button>
 <a class="gh-pill" href="https://github.com/1571379714-creator/arkos-arknova-ai/blob/main/README_ZH.md" target="_blank" rel="noreferrer" title="查看 Arkos 1.8 / 1.9 Universal 中文说明与本地强 AI 部署指南">1.8/1.9 ↗</a>
</div>

<style>
 .visual-style-switch{display:inline-flex;align-items:center;flex-shrink:0;gap:3px;white-space:nowrap;font-size:11px;line-height:1.2;color:inherit}
 .visual-style-switch span{margin-right:3px;opacity:.7}
 .visual-style-switch button{min-height:26px;padding:4px 7px;margin:0;border:1px solid transparent;border-radius:4px;background:transparent;color:inherit;font:inherit;cursor:pointer}
 .visual-style-switch button[aria-pressed="true"]{border-color:#729078;background:#e3ede3;color:#244732;font-weight:700}
 .visual-style-switch button:hover{background:#e3ede3;color:#244732}
 .gh-pill{display:inline-flex;align-items:center;margin-left:4px;padding:4px 8px;border-radius:999px;border:1px solid #729078;background:#e3ede3;color:#244732;font-weight:700;text-decoration:none}
 .gh-pill:hover{background:#d4e5d4}
</style>