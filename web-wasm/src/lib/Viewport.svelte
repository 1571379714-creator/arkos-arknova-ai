<script lang="ts">
 import {onMount} from 'svelte';
 export let minWidth=1280;
 export let minHeight=800;
 let frame:HTMLDivElement;
 let width=minWidth,height=minHeight,scale=1;
 onMount(()=>{
  const resize=()=>{const w=frame.clientWidth,h=frame.clientHeight;scale=Math.min(1,w/minWidth,h/minHeight);width=w/scale;height=h/scale;};
  const observer=new ResizeObserver(resize);observer.observe(frame);resize();
  return ()=>observer.disconnect();
 });
</script>
<div class="viewport-frame" bind:this={frame}>
 <div class="viewport-stage" style={`width:${width}px;height:${height}px;transform:scale(${scale})`}><slot/></div>
</div>
<style>
 .viewport-frame{position:fixed;inset:0;overflow:clip;background:#c6b68d}
 .viewport-stage{transform-origin:top left;position:relative;overflow:clip}
</style>
