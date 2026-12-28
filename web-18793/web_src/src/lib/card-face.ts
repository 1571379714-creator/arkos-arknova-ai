import type {ReferenceCard} from './reference-types';
import {effectiveAbilities} from './peaceful';
import {housingFacts} from './housing';
import {materialIcon} from './material-icons';
import {abilityNames} from './terminology';
import {abilityNamesEn, labelL, t, trServer, type Locale} from './i18n';

// Display vocabulary only. Execution and complete timing stay in the server DSL.
export type FaceLine={text:string;icon:string;hint?:string};
export type HousingFace={kind:string;icon:string;name:string;capacity:number;hint:string};
// Printed special-housing consumption is independent of classification size.
// Keep zero: it means eligible for that house without consuming its capacity.
export function faceHousing(card:ReferenceCard,loc:Locale='zh'):HousingFace[]{
 return (housingFacts(card).specialEnclosures||[]).map(({type,capacity})=>({
  kind:type,
  icon:type,
  name:labelL(type,loc),
  capacity,
  hint:loc==='en'
   ? `${labelL(type,loc)}: uses ${capacity} capacity${capacity===0?' (uses 0 capacity; still requires an eligible building)':''}`
   : `${labelL(type,loc)}：占用 ${capacity} 格容量${capacity===0?'（不占容量，仍须有合格的馆）':''}`,
 }));
}

const sponsorNamesZh:Record<string,string>={choose_card_source:'范围内取牌',replace_task_strength:'调整项目强度',paired_gains:'共同收益',optional_build:'免费建造',optional_tuck_from_hand:'垫牌换魅力',optional_move_action_card:'移动行动卡',place_card_tokens:'放置标记',optional_spend_card_token_as_icon:'标记代替图标',hire_association_worker:'解锁协会事务员',optional_duplicate_built_definition:'付费复制建筑',allow_cover_terrain:'允许覆盖地形',ignore_terrain_adjacency_requirements:'忽略邻接条件',choose_extra_uncovered_map_bonus:'复制地图奖励',allow_repeat_support:'再次支持项目',immunity:'免疫互动能力',choose_and_store:'选择动物体型',prohibit_play:'限制动物体型',ordered_optional_choices:'依次选择效果',discount_animal_cost:'动物费用折扣',place_unique_building:'放置独有建筑',draw_keep_discard:'抽牌并选择',optional_sell_hand_cards:'出售手牌',hunter:'狩猎',optional_spend_token_and_play_sponsor:'标记换赞助商',gain_resources:'图标换取收益',waive_one_animal_requirement:'减免动物条件',mark_display_animal:'标记展示区动物',optional_expand_standard_enclosure:'扩大标准饲养区',optional_choose_one:'选择远征效果',override_effective_enclosure_size:'调整饲养区需求',donation_money_discount:'捐赠费用折扣',optional_donate:'可选捐赠',search_discard:'从弃牌堆取回',special_enclosure_capacity:'特殊馆容量',suppress_placement_bonuses:'不领覆盖奖励',optional_relocate_buildings:'移动建筑'};
const sponsorNamesEn:Record<string,string>={choose_card_source:'Take card in range',replace_task_strength:'Adjust project strength',paired_gains:'Shared gain',optional_build:'Free build',optional_tuck_from_hand:'Pouch for Appeal',optional_move_action_card:'Move action card',place_card_tokens:'Place tokens',optional_spend_card_token_as_icon:'Spend token as icon',hire_association_worker:'Hire worker',optional_duplicate_built_definition:'Duplicate building',allow_cover_terrain:'Build on water/rock',ignore_terrain_adjacency_requirements:'Ignore terrain req.',choose_extra_uncovered_map_bonus:'Extra map bonus',allow_repeat_support:'Repeat project support',immunity:'Immune to attacks',choose_and_store:'Choose animal size',prohibit_play:'Restrict animal size',ordered_optional_choices:'Choose effects',discount_animal_cost:'Animal cost discount',place_unique_building:'Unique building',draw_keep_discard:'Draw & keep',optional_sell_hand_cards:'Sell hand cards',hunter:'Hunter',optional_spend_token_and_play_sponsor:'Token -> Sponsor',gain_resources:'Icon bonus',waive_one_animal_requirement:'Ignore 1 animal req.',mark_display_animal:'Mark display animal',optional_expand_standard_enclosure:'Expand enclosure',optional_choose_one:'Expedition choice',override_effective_enclosure_size:'Override enclosure size',donation_money_discount:'Donation discount',optional_donate:'Optional donation',search_discard:'Search discard',special_enclosure_capacity:'Special housing',suppress_placement_bonuses:'No placement bonuses',optional_relocate_buildings:'Relocate buildings'};
const timingIcons:Record<string,string>={immediate:'play',passive:'ongoing',income:'income',endgame:'endgame'};
const timingNamesZh:Record<string,string>={immediate:'打出',passive:'持续',income:'收入',endgame:'终局'};
const timingNamesEn:Record<string,string>={immediate:'On play',passive:'Passive',income:'Income',endgame:'Endgame'};

export function projectIconKind(f:any):string {
 const c=f?.condition||{};
 if(c.type==='distinct_animal_tags')return 'all_animals';
 if(c.type==='distinct_continent_tags')return 'all_continents';
 if(c.type==='count_animals'){
  if(c.printedStandardSizeMax)return 'animal_size_2';
  if(c.printedStandardSizeMin)return 'animal_size_4';
 }
 const raw=c.tag||c.animalTag;
 if(raw==='research')return 'science';
 return raw||'conservation';
}

export function projectMetric(f:any,loc:Locale='zh'):string {
 const c=f.condition||f.metric||{};
 if(c.type==='count_icons')return loc==='en'?`${labelL(c.tag==='research'?'science':c.tag,loc)} icons`:labelL(c.tag==='research'?'science':c.tag,loc)+'图标';
 if(c.type==='distinct_animal_tags')return t(loc,'不同动物类','Different animal categories');
 if(c.type==='distinct_continent_tags')return t(loc,'不同洲别','Different continents');
 if(c.type==='count_animals')return c.printedStandardSizeMin?t(loc,'大型动物 ≥4格','Large animals (size 4+)'):c.printedStandardSizeMax?t(loc,'小型动物 ≤2格','Small animals (size ≤2)'):t(loc,'动物张数','Animal count');
 if(c.type==='release_animal')return (loc==='en'?'Release · ':'放归 · ')+labelL(c.tag,loc);
 if(c.type==='exists_animal_with_matching_partner')return (loc==='en'?'Breed · ':'配对 · ')+labelL(c.animalTag,loc);
 if(c.type==='track')return labelL(c.track,loc);
 const metricsZh:Record<string,string>={supported_projects:'已支持项目',empty_buildable_hexes:'未覆盖可建造格',played_sponsor_cards:'已打出赞助商',distinct_building_shapes:'不同建筑形状',count_printed_conditions:'已打出牌的条件图标',min_building_counts:'贩售亭与休憩亭组数',independent_board_objectives:'四项布局目标'};
 const metricsEn:Record<string,string>={supported_projects:'Supported projects',empty_buildable_hexes:'Empty buildable spaces',played_sponsor_cards:'Played sponsors',distinct_building_shapes:'Distinct building shapes',count_printed_conditions:'Conditions on played cards',min_building_counts:'Kiosk + Pavilion sets',independent_board_objectives:'4 board layout goals'};
 if(loc==='en'&&metricsEn[c.type])return metricsEn[c.type];
 if(metricsZh[c.type])return metricsZh[c.type];
 if(c.type==='strictly_more_icons_than_right_neighbor')return loc==='en'?`More ${c.tagClass==='animal'?'animal':'continent'} icons than right neighbor`:(c.tagClass==='animal'?'动物类':'洲别')+'图标多于右邻';
 if(c.type==='maximum_icons_among_eligible_tags')return loc==='en'?`Unsupported base-project ${c.tagClass==='animal'?'animal':'continent'} icons`:'未用于基础保护项目的'+(c.tagClass==='animal'?'动物类':'洲别')+'图标';
 return t(loc,'依项目条件','Per project rules');
}

export function cardFaceLines(card:ReferenceCard,loc:Locale='zh'):FaceLine[]{
 const f=card.facts as any;
 if(card.kind==='animal'){
  const definitions=[...(f.abilityDefinitions||[]),...(f.reefDefinitions||[])];
  const describe=(a:any,reef:boolean):FaceLine=>{
   const d=definitions.find((d:any)=>d.type===a.type);
   let name=loc==='en'
    ? (a.type==='water_affinity'?'Water Affinity':abilityNamesEn[a.type])||d?.nameEn||a.type
    : (a.type==='water_affinity'?'亲水':abilityNames[a.type])||d?.nameZh||'能力详情';
   if(loc==='zh')name=name.replace('追加行动：','行动：');
   const replacement=card.displayMode==='peaceful'?f.peacefulAlternatives?.find((p:any)=>p.replacement.type===a.type):undefined;
   const after=d?.afterFinishing||replacement?.replacementTiming==='after_action_and_slide';
   const abilityIcon=String(a.type).replace(/_\d+$/,'');
   return {
    text:name+(a.value!==undefined?' '+(typeof a.value==='string'?labelL(a.value,loc):a.value):''),
    icon:reef?'coral':materialIcon(abilityIcon)?abilityIcon:after?'after_action':'play',
    hint:loc==='en'
     ? (reef?'Reef Dweller · ':after?'After action & slide · ':'Ability · ')+(d?.summaryEn||trServer(d?.summaryZh,loc)||'Click for full rules')
     : (reef?'珊瑚能力 · ':after?'行动完成并滑动后 · ':'普通能力 · ')+(d?.summaryZh||'点击查看完整结算说明'),
   };
  };
  const lines=[...effectiveAbilities(card,card.displayMode==='peaceful').map(a=>describe(a,false)),...(f.reefDwellerEffects||[]).map((a:any)=>describe(a,true))];
  return lines.length?lines:[{text:t(loc,'印刷收益','Printed rewards'),icon:'play',hint:t(loc,'无额外文字能力；按下方印刷值领取收益。','No extra text ability; gain printed rewards below.')}];
 }
 if(card.kind==='project'||card.kind==='baseProject')return [
  {text:projectMetric(f,loc),icon:'conservation'},
  {text:(f.slots||[]).map((x:any)=>x.condition.minimum??'').filter(String).join(' / ')||t(loc,'各档条件见详情','See details for tiers'),icon:'condition'},
  {text:(f.slots||[]).map((x:any)=>x.reward.conservation).join(' / ')+t(loc,' 保护点数',' CP'),icon:'conservation'},
 ];
 if(card.kind==='sponsor'){
  const sponsorNames=loc==='en'?sponsorNamesEn:sponsorNamesZh;
  const timingNames=loc==='en'?timingNamesEn:timingNamesZh;
  const lines:FaceLine[]=(f.effects||[]).map((e:any)=>{
   let text=e.op==='find_person_sponsor'?t(loc,'搜寻人物赞助商','Find Person Sponsor'):sponsorNames[e.op]||t(loc,'效果详情','See effect');
   if(e.op==='gain'){
    const resource=labelL(e.resource,loc);
    text=typeof e.count==='number'?`${resource} +${e.count}`:`${resource} · ${t(loc,'按条件','conditional')}`;
    if(e.trigger?.event==='icons_added'&&typeof e.count==='number')text=`${labelL(e.trigger.tag,loc)} → ${resource} +${e.count}`;
   }else if(e.op==='choose_card_source'&&typeof e.count==='number')text=loc==='en'?`Take ${e.count} in range`:`范围内取牌 ${e.count}`;
   else if(e.op==='replace_task_strength')text=loc==='en'?`Project strength ${e.strength}`:`项目强度 ${e.strength}`;
   else if(card.set==='marine'&&card.id==='250'&&e.op==='optional_sell_hand_cards')text=loc==='en'?`Reptile → sell up to ${e.maxCards} (${e.moneyPerCard} ea)`:`爬行 → 卖至多 ${e.maxCards} 张，每张 ${e.moneyPerCard} 元`;
   return {text,icon:timingIcons[e.category]||'play',hint:(timingNames[e.category]||t(loc,'效果','Effect'))+': '+trServer(card.rules[0],loc)};
  });
  return lines.length?lines:[{text:t(loc,'印刷收益','Printed rewards'),icon:'play'}];
 }
 if(card.kind==='endgame'){
  const lines:FaceLine[]=[{text:projectMetric(f,loc),icon:'endgame'}];
  if(f.scoring?.thresholds){
   lines.push(
    {text:f.scoring.thresholds.map((s:any)=>s.minimum).join(' / '),icon:'condition'},
    {text:f.scoring.thresholds.map((s:any)=>s.conservation).join(' / ')+t(loc,' 保护点数',' CP'),icon:'conservation'},
   );
  }else if(f.scoring?.type==='sum_satisfied'){
   const items=loc==='en'
    ? [{text:'Connect all water',icon:'water'},{text:'Connect all rock',icon:'rock'},{text:'Cover all border',icon:'build'},{text:'Full zoo coverage',icon:'build'}]
    : [{text:'全部水域邻接建筑',icon:'water'},{text:'全部岩石邻接建筑',icon:'rock'},{text:'覆盖全部边界可建格',icon:'build'},{text:'覆盖全部可建格',icon:'build'}];
   lines.push(...items.map(x=>({...x,text:x.text+' → 1'})));
  }else{
   lines.push({text:loc==='en'?`+${f.scoring?.conservationEach} each · max ${f.maxConservation} CP`:`每类 +${f.scoring?.conservationEach} · 最高 ${f.maxConservation} 保护点数`,icon:'conservation'});
  }
  return lines;
 }
 if(card.kind==='action'){
  if(f.faces)return Object.values(f.faces).map((face:any)=>({text:(face.level===1?'I':'II')+' · '+(loc==='en'?trServer(face.mechanismSummaryZh,loc):face.mechanismSummaryZh),icon:f.category}));
  const summariesZh:Record<string,string[]>={animals:['I · 动物 0 / 1 / 1 / 1 / 2','II · 动物 1 / 1 / 2 / 2 / 2','II · 强度5可得1声望'],build:['每格2钱币 · 总格数≤强度','I · 1个建筑','II · 可建多种建筑'],cards:['I · 抽/弃 1/1 · 1/0 · 2/1 · 2/0 · 3/1','II · 抽/弃 1/0 · 2/1 · 2/0 · 3/1 · 4/1','精选 · I需强度5 / II需强度3'],association:['声望2 · 合作动物园3 · 大学4 · 项目5','I · 1项任务','II · 可分配强度；最后可捐赠'],sponsors:['I · 1张赞助商，等级≤强度','II · 多张赞助商，总等级≤强度+1','或：推进休息，I得强度钱 / II得2倍钱']};
  const summariesEn:Record<string,string[]>={animals:['I · Animals 0 / 1 / 1 / 1 / 2','II · Animals 1 / 1 / 2 / 2 / 2','II · Strength 5 grants +1 Rep'],build:['2 Money/hex · total size ≤ X','I · 1 building','II · Multiple distinct buildings'],cards:['I · Draw/Disc 1/1 · 1/0 · 2/1 · 2/0 · 3/1','II · Draw/Disc 1/0 · 2/1 · 2/0 · 3/1 · 4/1','Snap · I at 5 / II at 3+'],association:['Rep 2 · Partner 3 · Uni 4 · Project 5','I · 1 task','II · Split strength; optional donate'],sponsors:['I · 1 Sponsor, level ≤ X','II · Sponsors, total level ≤ X+1','Or Break X: gain X (I) / 2X (II) money']};
  const map=loc==='en'?summariesEn:summariesZh;
  return (map[f.action]||[t(loc,'查看详细规则','View full rules')]).map(text=>({text,icon:f.action||'cards'}));
 }
 return [{text:t(loc,'点击查看完整规则','Click for full rules'),icon:'cards'}];
}

export function faceRequirements(card:ReferenceCard,loc:Locale='zh'):{icon:string;value?:string;hint:string}[]{
 const f=card.facts as any;const result:{icon:string;value?:string;hint:string}[]=[];
 if(f.water)result.push({icon:'water',value:String(f.water),hint:loc==='en'?`Adjacent to ${f.water} water space(s)`:'需要邻接 '+f.water+' 个水域格'});
 if(f.rock)result.push({icon:'rock',value:String(f.rock),hint:loc==='en'?`Adjacent to ${f.rock} rock space(s)`:'需要邻接 '+f.rock+' 个岩石格'});
 const counts=new Map<string,number>();
 for(const r of f.requirements||[]){
  if(typeof r==='string')counts.set(r,(counts.get(r)||0)+1);
  else if(r.op==='icon_count_at_least')counts.set(r.tag,(counts.get(r.tag)||0)+r.count);
  else if(r.op==='action_card_upgraded')result.push({icon:r.action,value:'II',hint:loc==='en'?`${labelL(r.action,loc)} action card upgraded (II)`:labelL(r.action,loc)+'行动卡已升级'});
  else result.push({icon:'condition',hint:t(loc,'特殊前置条件，点击查看详情','Special requirement; click for details')});
 }
 for(const [k,n] of counts){
  const match=k.match(/^(.+)_(\d+)$/);
  const icon=k==='partner_zoo'?'partner':k.endsWith('_ii')?k.slice(0,-3):match?match[1]:k;
  result.push({icon,value:k.endsWith('_ii')?'II':match?match[2]:n>1?String(n):undefined,hint:card.requirements.map(x=>trServer(x,loc)).join(loc==='en'?'; ':'；')});
 }
 return result;
}
