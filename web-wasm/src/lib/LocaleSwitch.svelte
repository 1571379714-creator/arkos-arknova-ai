<script lang="ts">
 import {onMount} from 'svelte';
 import {locale, setLocale, initializeLocale} from './i18n';
 onMount(initializeLocale);
</script>

<div class="locale-switch" role="group" aria-label={$locale==='en'?'Language':'语言'}>
 <button type="button" data-testid="locale-zh" aria-pressed={$locale==='zh'} on:click={()=>setLocale('zh')}>中文</button>
 <button type="button" data-testid="locale-en" aria-pressed={$locale==='en'} on:click={()=>setLocale('en')}>EN</button>
</div>

<style>
 .locale-switch{display:inline-flex;align-items:center;flex-shrink:0;gap:2px;white-space:nowrap;font-size:11px;line-height:1.2;color:inherit}
 .locale-switch button{min-height:26px;padding:4px 7px;margin:0;border:1px solid transparent;border-radius:4px;background:transparent;color:inherit;font:inherit;cursor:pointer}
 .locale-switch button[aria-pressed="true"]{border-color:#729078;background:#e3ede3;color:#244732;font-weight:700}
 .locale-switch button:hover{background:#e3ede3;color:#244732}
 .locale-switch button:focus-visible{outline:2px solid #46775a;outline-offset:2px}
 @media(max-width:440px){.locale-switch button{padding:3px 6px}}
</style>
