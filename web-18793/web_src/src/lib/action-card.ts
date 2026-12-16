import type {ReferenceCard, ReferenceDeck} from './reference-types';

export function actionReference(deck:ReferenceDeck|null, kind:string, variant=0, ruleset='base'):ReferenceCard|null {
 if(!deck)return null;
 // Never show a standard face for a different Marine action variant.
 if(variant)return deck.actions.find(c=>c.id===`${kind}_${variant}`)||null;
 return deck.actions.find(c=>(c.facts as any).action===kind&&c.set===ruleset)||null;
}

// Short, independently worded face labels. The server remains the rule authority.
export function actionFace(card:ReferenceCard, upgraded=false){
 const f=card.facts as any,kind=f.action||f.category,variant=f.variant||0;
 const face=f.faces?.[upgraded?'2':'1'];
 const lines:string[]=[];
 let values:string[]=[],tableLabel='强度',tableIcon=kind;
 if(kind==='animals'){
  values=(upgraded?[1,1,2,2,2]:[0,1,1,1,2]).map(String);tableLabel='可打动物';
  lines.push(upgraded?'从手牌／声望范围打出':'从手牌打出动物','支付费用并合法安置');
  if(upgraded)lines.push('展示区：另付槽位钱币','强度 ≥5：可先得1声望');
 }else if(kind==='build'){
  values=[1,2,3,4,5].map(n=>String(n+(variant===3?1:0)));tableLabel='总格数上限';
  lines.push(upgraded?(variant===3?'可建多栋，饲养区可同型':'可建多栋，各型号限1栋'):'建造1栋建筑','每格支付2钱币');
  if(upgraded)lines.push('可建鸟禽馆、爬行馆','可覆盖需升级的格子');
  else if(card.set==='marine')lines.push('可建大小水族馆（须邻水）');
 }else if(kind==='cards'){
  const draws=upgraded?[1,2,2,3,4]:[1,1,2,2,3],discards=variant===1?[0,0,0,0,0]:upgraded?[0,1,0,1,1]:[1,0,1,0,1];
  values=draws.map((n,i)=>`${n}/${discards[i]}`);tableLabel='取牌 / 弃牌';
  lines.push(upgraded?'取牌：牌库／声望范围':'取牌：牌库');
  const snap=variant===3?(upgraded?2:3):(upgraded?3:5);
  lines.push(`或强度 ≥${snap}：精选1张`,...(variant===3&&upgraded?['强度 ≥5：可精选2张']:[]),'精选不限声望；休息 +2');
 }else if(kind==='association'){
  values=['—','声望','合作','大学','项目'];tableLabel='任务所需强度';
  lines.push(upgraded?'执行不同任务，强度相加':'执行1项任务','派出协会事务员');
  if(upgraded)lines.push('可支持声望范围内项目','完成任务后可捐赠1次');
  else lines.push('声望任务：获得2声望');
 }else if(kind==='sponsors'){
  values=[1,2,3,4,5].map(n=>String(n+(upgraded?1:0)));tableLabel='等级合计上限';
  lines.push(upgraded?'打出多张，总等级 ≤强度+1':'打出1张，等级 ≤强度');
  if(upgraded)lines.push('可打声望范围内赞助商');
  lines.push(`或得${upgraded?'2×强度':'强度'}钱币`,`并推进休息${upgraded?'强度':'同等'}格`);
 }
 const extras:Record<string,[string,string]>={
  build_1:['另付3钱建1休憩亭，不占强度','另付2钱建1休憩亭，不占强度'],
  build_2:['另付3钱建1贩售亭，不占强度','另付2钱建1贩售亭，不占强度'],
  build_3:['建造预算：强度 +1','建造预算：强度 +1'],
  build_4:['可加付2钱覆盖1水／岩格','可覆盖1水／岩格，并得2钱'],
  cards_1:['本行动取牌后不用弃牌','本行动取牌后不用弃牌'],
  cards_2:['取牌前：可刨挖1','取牌前：可刨挖2'],
  cards_3:['精选门槛降至强度3','精选门槛降至2；强度5可取2'],
  cards_4:['滑动后：可付2钱机灵1','滑动后：可免费机灵1'],
  animals_1:['强度 ≥5：可改打1只，忽略1条件','强度 ≥3：可改打1只，忽略1条件'],
  animals_2:['行动后：无动物手牌可公开，狩猎4','行动后：无动物手牌可公开，狩猎6'],
  animals_3:['首只动物费用 −2','每只动物可另付2钱得1魅力'],
  animals_4:['行动后：可标记1张展示区动物','行动后可标记；打自标动物得1声望'],
  association_1:['合作动物园取自供应，可重复洲别','合作、大学取自供应，可重复'],
  association_2:['项目任务可改为解锁1事务员','每额外派1事务员：任务强度 −2'],
  association_3:['行动强度高于任务：得1X','捐赠按现有X数减钱，不消耗X'],
  association_4:['强度 ≥5：可改为移至1，再作其他行动','任务后：可用取1牌代替捐赠'],
  sponsors_1:['行动前／后：可用1X与5钱互换','可用1X与5钱互换；也可换1声望'],
  sponsors_2:['本行动获得钱时：额外 +3钱（1次）','本行动获得钱时：额外 +5钱（1次）'],
  sponsors_3:['行动前／后：弃1赞助商得4钱','弃1牌得4钱，或1赞助商等级 −2'],
  sponsors_4:['可弃1赞助商，精选1展示区赞助商','休息分支：可弃1牌，按等级付钱打1赞助商'],
 };
 return {kind,variant,upgraded,lines,values,tableLabel,tableIcon,extra:extras[`${kind}_${variant}`]?.[upgraded?1:0]||'',fullExtra:face?.mechanismSummaryZh||''};
}
