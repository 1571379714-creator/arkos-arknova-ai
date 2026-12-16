<script lang="ts">
 import {onMount} from 'svelte';
 // Fit a complete group without scrollbars or clipping individual controls.
 export let className='';
 let host:HTMLDivElement,content:HTMLDivElement;
 let scale=1;
 onMount(()=>{
  let frame=0;
  const measure=()=>{
   cancelAnimationFrame(frame);
   frame=requestAnimationFrame(()=>{
    const next=Math.min(1,host.clientWidth/Math.max(1,content.scrollWidth),host.clientHeight/Math.max(1,content.scrollHeight));
    if(Math.abs(next-scale)>.0001)scale=next;
   });
  };
  const resize=new ResizeObserver(measure);resize.observe(host);resize.observe(content);
  const mutation=new MutationObserver(measure);mutation.observe(content,{subtree:true,childList:true,characterData:true});measure();
  return()=>{cancelAnimationFrame(frame);resize.disconnect();mutation.disconnect()};
 });
</script>
<div class={`fit-area ${className}`} bind:this={host} data-fit-scale={scale}>
 <div class="fit-content" bind:this={content} style={`transform:scale(${scale})`}><slot/></div>
</div>
<style>
 .fit-area{min-width:0;min-height:0;height:100%;position:relative}
 .fit-content{width:100%;transform-origin:top left;display:flow-root}
</style>
