<script lang="ts">
 import GameIcon from './GameIcon.svelte';
 import {locale,t} from './i18n';
 export let tiles:{id:string;disabled:boolean}[]=[];
 export let selected='';
 export let onchoose:(id:string)=>void=()=>{};
 const namesZh:Record<string,string>={marketing:'营销',extra_shift_1:'加班1',ignore_animal_requirements_3:'动物条件减免3',base_project_requirement_icon_1:'基础项目图标替代1'};
 const namesEn:Record<string,string>={marketing:'Marketing',extra_shift_1:'Extra Shift 1',ignore_animal_requirements_3:'Ignore 3 Animal Req.',base_project_requirement_icon_1:'Base Project Wild Icon'};
 $: names=$locale==='en'?namesEn:namesZh;
 const icons:Record<string,string>={marketing:'sponsors',extra_shift_1:'worker',ignore_animal_requirements_3:'animals',base_project_requirement_icon_1:'conservation'};
</script>
{#if tiles.length}<div class="held-bonuses" role="group" aria-label={t($locale,'持有未用奖励板块','Held Bonus Tiles')}><span>{t($locale,'持有灰片','Held Bonus Tiles')}</span><div class="held-bonus-tiles">{#each tiles as tile}<button class:chosen={selected===tile.id} disabled={tile.disabled} aria-pressed={selected===tile.id} aria-label={t($locale,'使用灰片 · ','Use bonus tile · ')+names[tile.id]} title={names[tile.id]} on:click={()=>onchoose(tile.id)}><GameIcon kind={icons[tile.id]} size={30}/><b>{names[tile.id]}</b></button>{/each}</div><small>{selected==='ignore_animal_requirements_3'?t($locale,'下一只动物使用条件减免3，再次点击可取消。','Applies Ignore 3 Requirements to next animal; click again to cancel.'):selected==='base_project_requirement_icon_1'?t($locale,'下一次支持基础保护项目时替代1枚图标；手牌及发布项目不使用此片。','Substitutes 1 icon on your next Base Conservation Project.'):t($locale,'动物／项目灰片随下一次确认使用；营销／加班点击后进入结算。','Click Marketing/Extra Shift to resolve immediately; animal/project tiles apply on next play.')}</small></div>{/if}
<style>
 .held-bonuses{display:grid;gap:6px;margin:9px 0;color:#455a4b}.held-bonuses>span{font-size:12px;font-weight:700}.held-bonus-tiles{display:flex;flex-wrap:wrap;gap:7px}.held-bonus-tiles button{display:flex;flex-direction:column;align-items:center;justify-content:center;gap:4px;flex:0 0 126px;width:126px;height:70px;box-sizing:border-box;padding:5px;border:1px solid #9d9d86;border-radius:9px 3px 9px 3px;background:#dedfd3;color:#3b5146}.held-bonus-tiles b{font-size:11px;line-height:15px;white-space:nowrap}.held-bonus-tiles button.chosen{outline:2px solid #be8726;outline-offset:1px;background:#f0e7bc}.held-bonus-tiles button:disabled{opacity:.46;cursor:default}.held-bonuses small{font-size:11px;line-height:16px}
</style>
