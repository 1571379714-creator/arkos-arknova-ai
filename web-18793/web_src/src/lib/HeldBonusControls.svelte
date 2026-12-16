<script lang="ts">
 import GameIcon from './GameIcon.svelte';
 export let tiles:{id:string;disabled:boolean}[]=[];
 export let selected='';
 export let onchoose:(id:string)=>void=()=>{};
 const names:Record<string,string>={marketing:'营销',extra_shift_1:'加班1',ignore_animal_requirements_3:'动物条件减免3',base_project_requirement_icon_1:'基础项目图标替代1'};
 const icons:Record<string,string>={marketing:'sponsors',extra_shift_1:'worker',ignore_animal_requirements_3:'animals',base_project_requirement_icon_1:'conservation'};
</script>
{#if tiles.length}<div class="held-bonuses" role="group" aria-label="持有未用奖励板块"><span>持有灰片</span><div class="held-bonus-tiles">{#each tiles as tile}<button class:chosen={selected===tile.id} disabled={tile.disabled} aria-pressed={selected===tile.id} aria-label={'使用灰片 · '+names[tile.id]} title={names[tile.id]} on:click={()=>onchoose(tile.id)}><GameIcon kind={icons[tile.id]} size={30}/><b>{names[tile.id]}</b></button>{/each}</div><small>{selected==='ignore_animal_requirements_3'?'下一只动物使用条件减免3，再次点击可取消。':selected==='base_project_requirement_icon_1'?'下一次支持基础保护项目时替代1枚图标；手牌及发布项目不使用此片。':'动物／项目灰片随下一次确认使用；营销／加班点击后进入结算。'}</small></div>{/if}
<style>
 .held-bonuses{display:grid;gap:6px;margin:9px 0;color:#455a4b}.held-bonuses>span{font-size:12px;font-weight:700}.held-bonus-tiles{display:flex;flex-wrap:wrap;gap:7px}.held-bonus-tiles button{display:flex;flex-direction:column;align-items:center;justify-content:center;gap:4px;flex:0 0 126px;width:126px;height:70px;box-sizing:border-box;padding:5px;border:1px solid #9d9d86;border-radius:9px 3px 9px 3px;background:#dedfd3;color:#3b5146}.held-bonus-tiles b{font-size:11px;line-height:15px;white-space:nowrap}.held-bonus-tiles button.chosen{outline:2px solid #be8726;outline-offset:1px;background:#f0e7bc}.held-bonus-tiles button:disabled{opacity:.46;cursor:default}.held-bonuses small{font-size:11px;line-height:16px}
</style>
