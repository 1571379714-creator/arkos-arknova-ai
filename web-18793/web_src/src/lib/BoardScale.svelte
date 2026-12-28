<script lang="ts">
 import {onMount} from 'svelte';
 export let baseWidth=900;
 export let expand=false;
 export let maxScale=1;
 export let responsiveBelow=0;
 let host:HTMLDivElement,content:HTMLDivElement;
 let available=baseWidth,measuredHeight=0,viewportWidth=1200;
 $: passthrough=responsiveBelow>0&&viewportWidth<=responsiveBelow;
 $: contentWidth=passthrough?available:(expand?Math.max(baseWidth,available/maxScale):baseWidth);
 $: scale=passthrough?1:Math.min(maxScale,available/contentWidth);
 $: height=passthrough?0:measuredHeight*scale;
 onMount(()=>{
  const resize=()=>{viewportWidth=window.innerWidth;available=host.clientWidth;measuredHeight=content.offsetHeight};
  const observer=new ResizeObserver(resize);observer.observe(host);observer.observe(content);
  window.addEventListener('resize',resize);
  resize();
  return()=>{observer.disconnect();window.removeEventListener('resize',resize)};
 });
</script>
<div class="board-scale" class:board-scale-responsive={passthrough} bind:this={host} style={passthrough?'':`height:${height?height+'px':'auto'}`} data-board-scale={scale} data-board-width={contentWidth}>
 <div class="board-scale-content" bind:this={content} style={passthrough?'':`width:${contentWidth}px;transform:scale(${scale});position:${height?'absolute':'relative'}`}><slot/></div>
</div>
<style>.board-scale{position:relative;min-width:0;width:100%;overflow:clip;overflow-clip-margin:3px}.board-scale-content{transform-origin:top left;left:0;top:0;display:flow-root}.board-scale.board-scale-responsive{height:auto!important;overflow:visible}.board-scale.board-scale-responsive>.board-scale-content{width:100%!important;max-width:100%;transform:none!important;position:relative!important}</style>
