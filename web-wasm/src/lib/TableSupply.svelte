<script lang="ts">
 import GameIcon from './GameIcon.svelte';
 export let progress=0;export let limit=9;export let deck=0;export let discard=0;
</script>
<section class="table-supply" aria-label="休息与牌库">
 <div class="break-counter" data-motion-key="table:break" data-motion-value={`${progress}/${limit}`} title={`休息进度 ${progress} / ${limit}`}><b>{progress} / {limit}</b><GameIcon kind="break" size={36} framed={false}/></div>
 <div class="break-progress" role="progressbar" aria-label="休息进度" aria-valuemin={0} aria-valuemax={limit} aria-valuenow={progress}>{#each Array(limit) as _,i}<i data-motion-key={`table:break-step:${i}`} data-motion-value={i<progress} class:filled={i<progress}></i>{/each}</div>
 <div class="deck-counters"><span data-motion-key="table:deck" data-motion-value={deck} title="牌库剩余卡牌"><GameIcon kind="cards" size={26}/><b>{deck}</b></span><span data-motion-key="table:discard" data-motion-value={discard} title="弃牌堆卡牌"><span class="discard-pile" aria-hidden="true"><i></i><i></i></span><b>{discard}</b></span></div>
</section>
<style>
 .table-supply{box-sizing:border-box;padding:7px 9px;background:#e4cdb3;border:1px solid #a28c71;border-radius:4px;color:#302e28}.break-counter{display:flex;align-items:center;justify-content:flex-end;gap:12px;height:40px;font:bold 20px Arial}.break-progress{display:flex;gap:3px;height:6px;margin:4px 0 8px}.break-progress i{flex:1;background:#b89c7c;border-radius:1px}.break-progress i.filled{background:#495b4d}.deck-counters{display:flex;justify-content:space-around;border-top:1px solid #b5a084;padding-top:6px}.deck-counters>span{display:flex;align-items:center;gap:8px;font:700 14px Arial}.discard-pile{position:relative;width:24px;height:26px}.discard-pile i{position:absolute;width:16px;height:21px;border:2px solid #4a574b;border-radius:2px;background:#b5aa90;top:2px;left:2px;transform:rotate(-9deg)}.discard-pile i+ i{left:6px;top:1px;transform:rotate(6deg);background:#dbcfb4}
</style>
