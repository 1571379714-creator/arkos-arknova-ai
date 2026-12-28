<script lang="ts">
 import {onMount} from 'svelte';
 import {visualStyle,setVisualStyle,initializeVisualStyle} from './visual-style';
 import {locale,t} from './i18n';
 onMount(initializeVisualStyle);
</script>

<div class="visual-style-switch" role="group" aria-label={t($locale,'卡面样式','Card Style')}>
 <span>{t($locale,'卡面','Art')}</span>
 <button type="button" aria-pressed={$visualStyle==='image'} on:click={()=>setVisualStyle('image')}>{t($locale,'新版图片','Card Art')}</button>
 <button type="button" aria-pressed={$visualStyle==='reference'} on:click={()=>setVisualStyle('reference')}>{t($locale,'原版样式','Classic')}</button>
 <button type="button" aria-pressed={$visualStyle==='original'} on:click={()=>setVisualStyle('original')}>{t($locale,'自绘','Vector')}</button>
</div>

<style>
 .visual-style-switch{display:inline-flex;align-items:center;flex-shrink:0;gap:2px;white-space:nowrap;font-size:11px;line-height:1.2;color:inherit}
 .visual-style-switch span{margin-right:4px;opacity:.7}
 .visual-style-switch button{min-height:26px;padding:4px 7px;margin:0;border:1px solid transparent;border-radius:4px;background:transparent;color:inherit;font:inherit;cursor:pointer}
 .visual-style-switch button[aria-pressed="true"]{border-color:#729078;background:#e3ede3;color:#244732;font-weight:700}
 .visual-style-switch button:hover{background:#e3ede3;color:#244732}
 .visual-style-switch button:focus-visible{outline:2px solid #46775a;outline-offset:2px}
 @media(max-width:440px){.visual-style-switch span{display:none}.visual-style-switch button{padding:3px 6px}}
</style>
