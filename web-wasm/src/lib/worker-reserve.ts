import {effectText,type MapDefinition,type MapEffect} from './map-types';

export function workerReserveSlots(map:MapDefinition|undefined,workers:number){
 const reserve=map?.workerReserve;
 return [1,2,3].map(ordinal=>{
  const slot=reserve?.reserveSlots?.find(s=>s.ordinal===ordinal);
  // Explicit slot tables already contain the last-worker reward. Never add it twice.
  const effects:MapEffect[]=[...(reserve?.everyNewWorkerReward||[]),...(slot?slot.effects:ordinal===3?reserve?.lastReserveWorkerHiredReward||[]:[])];
  const total=slot?.totalWorkersAfterHire??ordinal+1;
  return {ordinal,total,effects,unlocked:workers>=total,description:effects.length?effects.map(effectText).join('，'):'无额外奖励'};
 });
}

export function workerRewardBadge(effects:MapEffect[]){
 if(effects.length>1)return `${effects.length}项`;
 const e=effects[0];if(!e)return '';
 if(e.op==='gain')return `${({conservation:'♧',reputation:'◆',money:'$',x_tokens:'X'} as Record<string,string>)[e.resource||'']||'+'}${e.count??1}`;
 return ({upgrade_action_card:'II',mask_next_action_strength:'↑',reveal_until_match:'人物',take_card:'取牌'} as Record<string,string>)[e.op]||'奖励';
}
