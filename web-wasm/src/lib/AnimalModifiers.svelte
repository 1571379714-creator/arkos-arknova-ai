<script lang="ts">
 import {label} from './types';import type {Player,Resolution} from './types';
 export let player:Player;export let resolution:Resolution;export let requirements:string[]=[];export let disabled=false;
 export let waiver=false;export let waiverRequirement='';export let camouflage='';export let camouflageRequirement='';export let extraPayment=false;
 $: choices=[...new Set(requirements)];
 $: waiverAvailable=resolution.variant===1&&resolution.played===0&&resolution.power>=(resolution.upgraded?3:5)&&resolution.input?.kind!=='wazaSmallAnimal';
 const requirementLabel=(req:string)=>({university:'大学',science:'科研',animals_ii:'动物II',partner_zoo:'合作动物园',reputation_3:'声望3'} as Record<string,string>)[req]||label(req);
</script>
<div class="animal-modifiers">
 {#if waiverAvailable}<div role="group" aria-label="动物1单只豁免"><button class:chosen={waiver} aria-pressed={waiver} {disabled} on:click={()=>waiver=!waiver}>单只模式 · 忽略1枚前置</button>{#if waiver}<div class="requirements">{#each choices as req}<button class:chosen={waiverRequirement===req} aria-pressed={waiverRequirement===req} {disabled} on:click={()=>waiverRequirement=req}>动物1豁免 · {requirementLabel(req)}</button>{/each}</div><small>本次主行动只打1只；费用、住房、水岩及展示区范围照常。</small>{/if}</div>{/if}
 {#if player.camouflages?.length}<div role="group" aria-label="伪装条件豁免"><button class:chosen={!camouflage} aria-pressed={!camouflage} {disabled} on:click={()=>camouflage=''}>保留伪装</button>{#each player.camouflages as source}<button class:chosen={camouflage===source} aria-pressed={camouflage===source} {disabled} on:click={()=>camouflage=source}>使用 {source} 的伪装</button>{/each}{#if camouflage}<div class="requirements">{#each choices as req}<button class:chosen={camouflageRequirement===req} aria-pressed={camouflageRequirement===req} {disabled} on:click={()=>camouflageRequirement=req}>伪装豁免 · {requirementLabel(req)}</button>{/each}</div>{/if}</div>{/if}
 {#if resolution.variant===3&&resolution.upgraded}<div role="group" aria-label="动物3额外付款"><button class:chosen={extraPayment} aria-pressed={extraPayment} disabled={disabled||player.money<2} on:click={()=>extraPayment=!extraPayment}>额外支付2钱 · 魅力 +1</button><small>随本只动物入园费用一起支付，每只动物分别选择。</small></div>{/if}
</div>
<style>.animal-modifiers{display:grid;gap:9px;margin:10px 0}.animal-modifiers button{height:38px;min-width:145px;padding:4px 10px;margin:3px 6px 3px 0;background:#e5ebd8;border:1px solid #829682;border-radius:4px;color:#355246;font-size:12px;cursor:pointer}.animal-modifiers button.chosen{background:#ead699;border-color:#b78324;box-shadow:inset 0 0 0 1px #b78324}.animal-modifiers button:disabled{opacity:.45;cursor:default}.requirements{display:flex;flex-wrap:wrap;gap:2px}.animal-modifiers small{display:block;font-size:12px;line-height:1.6;color:#65745e}</style>
