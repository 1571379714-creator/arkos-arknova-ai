<script lang="ts">
 import AssociationTile from './AssociationTile.svelte';import MapReward from './MapReward.svelte';
 import {effectText,type MapDefinition} from './map-types';
 export let map:MapDefinition|undefined=undefined;export let partners:string[]=[];export let universities:string[]=[];
 export let developmentClaims:number[]|undefined=undefined;
 export let associationUpgraded=false;export let ownerKey:string|number='preview';
 $: partnerLimit=associationUpgraded?4:2;
</script>
<aside class="zoo-developments" aria-label="合作动物园与大学发展奖励">
 {#each [{kind:'partner',name:'合作动物园',slots:map?.partnerZooSlots||[],owned:partners},{kind:'university',name:'大学',slots:map?.universitySlots||[],owned:universities}] as group}
 <div class="development-track" class:university={group.kind==='university'} aria-label={group.name} data-capacity={group.kind==='partner'?partnerLimit:3}>
  {#if group.kind==='partner'}<div class="capacity" title={`协会 ${associationUpgraded?'II':'I'}：合作动物园上限 ${partnerLimit}`}><span>合作动物园</span><b data-motion-key={`partner-capacity:${ownerKey}`} data-motion-value={partnerLimit}>{partners.length} / {partnerLimit}</b></div>{/if}
  {#each [...group.slots].reverse() as slot}
   {@const locked=group.kind==='partner'&&slot.ordinal>partnerLimit}
   <div class="development-slot" class:locked data-locked={locked} data-slot={slot.ordinal} data-motion-key={`development:${ownerKey}:${group.kind}:${slot.ordinal}`} data-motion-value={JSON.stringify([group.owned[slot.ordinal-1]||'',locked])} class:claimed={group.owned.length>=slot.ordinal} title={`${group.name} ${slot.ordinal}${locked?' · 升级协会 II 后解锁':''}：${slot.effects.length?slot.effects.map(effectText).join('，'):'无额外奖励'}`}>
    <b>{slot.ordinal}</b>
    {#if locked}<span class="upgrade-lock" aria-label="需要协会 II"><svg viewBox="0 0 16 18" aria-hidden="true"><path d="M4 8V5a4 4 0 0 1 8 0v3"/><rect x="2" y="8" width="12" height="9" rx="2"/><path d="M8 11v3"/></svg>II</span>{/if}
    {#if group.owned[slot.ordinal-1]}<span data-motion-key={`development:${group.kind}:${group.owned[slot.ordinal-1]}`} data-motion-origin={`association:${group.kind}:${group.owned[slot.ordinal-1]}`}><AssociationTile kind={group.kind} target={group.owned[slot.ordinal-1]} readonly/></span>{:else}<MapReward effects={slot.effects}/>{/if}
   </div>
  {/each}
  {#if group.owned.length>group.slots.length}<div class="extra-tokens">{#each group.owned.slice(group.slots.length) as target (target)}<span data-motion-key={`development:${group.kind}:${target}`} data-motion-origin={`association:${group.kind}:${target}`}><AssociationTile kind={group.kind} {target} readonly/></span>{/each}</div>{/if}
 </div>
 {/each}
 {#if map?.pairedDevelopmentBonuses?.length}<details class="paired-development" aria-label="合作动物园和大学联动奖励"><summary title="点击查看合作动物园与大学的组合发展奖励">联动 {map.pairedDevelopmentBonuses.filter(pair=>(developmentClaims?developmentClaims.includes(pair.ordinal):partners.length>=pair.requiredPartnerZoos&&universities.length>=pair.requiredUniversities)).length}/{map.pairedDevelopmentBonuses.length}</summary><div class="paired-popover">
 {#each map.pairedDevelopmentBonuses as pair}{@const claimed=(developmentClaims?developmentClaims.includes(pair.ordinal):partners.length>=pair.requiredPartnerZoos&&universities.length>=pair.requiredUniversities)}
 <div class:claimed title={pair.effects.map(effectText).join('，')}><strong>{pair.requiredPartnerZoos} 园 + {pair.requiredUniversities} 大学 {claimed?'✓':''}</strong><MapReward effects={pair.effects}/><small>{Math.min(partners.length,pair.requiredPartnerZoos)}/{pair.requiredPartnerZoos} 园 · {Math.min(universities.length,pair.requiredUniversities)}/{pair.requiredUniversities} 大学</small></div>
 {/each}</div></details>{/if}
</aside>
<style>
 .paired-development{position:absolute;z-index:45;top:-10px;left:50%;transform:translateX(-50%);font-size:10px}.paired-development summary{list-style:none;white-space:nowrap;cursor:pointer;border:1px solid #9b986f;border-radius:10px;background:#f4e8bf;padding:2px 8px;color:#556048;box-shadow:0 1px 3px #33452d22}.paired-development summary::-webkit-details-marker{display:none}.paired-popover{position:absolute;top:24px;right:-15px;width:210px;box-sizing:border-box;padding:8px;border:1px solid #9b986f;border-radius:6px;background:#fbf5e1;box-shadow:0 4px 16px #1f372d44;display:grid;gap:7px}.paired-popover>div{border:1px solid #c2b889;padding:5px;display:flex;flex-direction:column;align-items:center;gap:3px;text-align:center}.paired-popover .claimed{background:#d6e6cb}.paired-popover small{font-size:10px}.paired-popover :global(.map-reward){max-width:100%}.zoo-developments{position:relative}

 .capacity{height:20px;display:flex;align-items:center;justify-content:space-between;padding:0 4px;border-bottom:1px solid #ffffff55;color:#493e4e;font:9px/1 Arial,'Microsoft YaHei',sans-serif;white-space:nowrap}.capacity>b{font-size:11px;font-variant-numeric:tabular-nums}.development-slot.locked{background:repeating-linear-gradient(135deg,#51465c18 0 4px,transparent 4px 9px)}.development-slot.locked :global(.map-reward){opacity:.38;filter:saturate(.35)}.upgrade-lock{position:absolute;top:5px;left:4px;display:flex;align-items:center;gap:2px;font:bold 10px/12px Arial;color:#58445f}.upgrade-lock svg{width:10px;height:12px;fill:#d9cedd;stroke:currentColor;stroke-width:1.7;stroke-linecap:round;stroke-linejoin:round}
 .zoo-developments{display:flex;flex-direction:column;justify-content:space-between;gap:9px;padding:5px;background:repeating-linear-gradient(90deg,#f3ecd2 0 12px,#d7ceb599 12px 13px);border:1px solid #777963;border-radius:4px;min-width:0}.development-track{border:2px solid #776075;border-radius:5px;overflow:hidden;background:linear-gradient(135deg,#d7aecf,#ceb3d5)}.development-track.university{border-color:#608da0;background:linear-gradient(135deg,#b8d9df,#8cc7e0)}.development-slot{height:76px;box-sizing:border-box;position:relative;padding:19px 10px 5px;display:flex;align-items:center;justify-content:center;border-bottom:1px solid #ffffff55}.development-slot:last-child{border-bottom:0}.development-slot>b{position:absolute;top:4px;left:50%;transform:translateX(-50%);color:#fffdf3;text-shadow:-1px -1px #626d70,1px 1px #626d70;font:bold 15px Arial}.development-slot.claimed{background:#fff3}.development-slot :global(.map-reward){width:62px;height:48px;background:#f5dfa4;border:1px solid #95855c;clip-path:polygon(50% 0,100% 24%,94% 79%,50% 100%,6% 79%,0 24%);border-radius:0;box-shadow:none}.development-slot :global(.map-reward small){font-size:8px;line-height:13px;padding:0 4px}.development-slot :global(.map-reward.empty){background:#7c93a833;opacity:.45}.development-slot :global(.association-tile){width:65px;min-width:65px;height:54px;padding:2px;gap:0}.development-slot :global(.tile-name){display:none}.extra-tokens{display:flex;flex-direction:column;align-items:center;gap:3px;padding:4px}.extra-tokens :global(.association-tile){width:63px;min-width:63px;height:48px}.extra-tokens :global(.tile-name){display:none}
@media(max-width:640px){
 .zoo-developments{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:6px;padding:6px}
 .development-slot{height:58px;padding:14px 6px 4px}
 .development-slot>b{font-size:12px;top:2px}
 .development-slot :global(.map-reward){width:54px;height:40px}
 .development-slot :global(.association-tile){width:56px;min-width:56px;height:44px}
 .paired-development{position:static;transform:none;grid-column:1/-1;justify-self:center}
 .paired-popover{position:fixed;left:12px;right:12px;top:auto;bottom:max(16px,env(safe-area-inset-bottom));width:auto;max-width:340px;margin:0 auto;z-index:200}
}
</style>
