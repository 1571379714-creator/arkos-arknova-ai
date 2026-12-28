<script lang="ts">
 import AssociationTile from './AssociationTile.svelte';import GameIcon from './GameIcon.svelte';
 import {locale,t} from './i18n';
 export let partners:string[]=[];export let universities:string[]=[];export let unavailable:(kind:string,cost:number)=>boolean=()=>true;export let ontask:(kind:string,target?:string)=>void=()=>{};
 export let strengthReduction=0;export let disabled=false;
 export let panel='partner';export let projectAvailable=false;
 const strength=(base:number,reduction:number)=>Math.max(0,base-reduction);
 $: hasPartners=partners.length>0&&!unavailable('partner',3);
 $: hasUniversities=universities.length>0&&!unavailable('university',4);
 $: if(panel==='partner'&&!hasPartners||panel==='university'&&!hasUniversities||panel==='project'&&!projectAvailable){panel=hasPartners?'partner':hasUniversities?'university':projectAvailable?'project':''}
</script>
<div class="association-choices" aria-label={t($locale,'协会任务按钮','Association Tasks')}>
 <div class="association-task-tabs" aria-label={t($locale,'选择协会任务','Choose Association Task')}>
  {#if !unavailable('reputation',2)}<button class="reputation-task" {disabled} title={t($locale,'强度 ','Strength ')+strength(2,strengthReduction)} on:click={()=>ontask('reputation')}><GameIcon kind="reputation" size={22}/><span>{t($locale,'声望 +2','Rep +2')}</span><small>{strength(2,strengthReduction)}</small></button>{/if}
  {#if hasPartners}<button class:active={panel==='partner'} aria-pressed={panel==='partner'} {disabled} on:click={()=>panel='partner'}><GameIcon kind="partner" size={22}/><span>{t($locale,'合作动物园','Partner Zoo')}</span><small>{strength(3,strengthReduction)}</small></button>{/if}
  {#if hasUniversities}<button class:active={panel==='university'} aria-pressed={panel==='university'} {disabled} on:click={()=>panel='university'}><GameIcon kind="university" size={22}/><span>{t($locale,'大学','University')}</span><small>{strength(4,strengthReduction)}</small></button>{/if}
  {#if projectAvailable}<button class:active={panel==='project'} aria-pressed={panel==='project'} {disabled} on:click={()=>panel='project'}><GameIcon kind="conservation" size={22}/><span>{t($locale,'保护项目','Project')}</span><small>{strength(5,strengthReduction)}</small></button>{/if}
 </div>
 {#if panel==='partner'&&hasPartners}<div class="tokens" aria-label={t($locale,'选择合作动物园','Choose Partner Zoo')}>{#each partners as tag}<AssociationTile kind="partner" target={tag} {disabled} onclick={()=>ontask('partner',tag)}/>{/each}</div>{/if}
 {#if panel==='university'&&hasUniversities}<div class="tokens" aria-label={t($locale,'选择大学','Choose University')}>{#each universities as id}<AssociationTile target={id} {disabled} onclick={()=>ontask('university',id)}/>{/each}</div>{/if}
</div>
<style>
 .association-choices{display:flex;align-items:center;gap:12px;flex:none}
 .association-task-tabs{display:flex;align-items:center;gap:4px;flex:none}
 .association-task-tabs button{position:relative;box-sizing:border-box;display:flex;align-items:center;justify-content:center;gap:4px;height:44px;min-width:78px;padding:4px 18px 4px 6px;border:1px solid #bdc7b7;border-radius:5px;background:#edf0e5;color:#385749;cursor:pointer;white-space:nowrap;font-size:11px}
 .association-task-tabs button.active{background:#dbe8db;border-color:#698e76;box-shadow:inset 0 -2px #698e76}
 .association-task-tabs small{position:absolute;right:3px;top:3px;font:bold 10px/13px Arial;color:#536958}
 .association-task-tabs button:disabled{opacity:.4;cursor:default}
 .tokens{display:flex;align-items:center;gap:4px;flex:none}
</style>
