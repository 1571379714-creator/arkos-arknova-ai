<script lang="ts">
 import {onMount} from 'svelte';
 export let baseWidth=900;
 export let expand=false;
 export let maxScale=1;
 let host:HTMLDivElement,content:HTMLDivElement;
 let available=baseWidth,measuredHeight=0;
 $: contentWidth=expand?Math.max(baseWidth,available/maxScale):baseWidth;
 $: scale=Math.min(maxScale,available/contentWidth);
 $: height=measuredHeight*scale;
 onMount(()=>{
  const resize=()=>{available=host.clientWidth;measuredHeight=content.offsetHeight};
  const observer=new ResizeObserver(resize);observer.observe(host);observer.observe(content);resize();
  return()=>observer.disconnect();
 });
</script>
<div class="board-scale" bind:this={host} style={`height:${height?height+'px':'auto'}`} data-board-scale={scale} data-board-width={contentWidth}>
 <div class="board-scale-content" bind:this={content} style={`width:${contentWidth}px;transform:scale(${scale});position:${height?'absolute':'relative'}`}><slot/></div>
</div>
<style>.board-scale{position:relative;min-width:0;width:100%;overflow:clip;overflow-clip-margin:3px}.board-scale-content{transform-origin:top left;left:0;top:0;display:flow-root}</style>
