import type {ReferenceCard} from './reference-types';

const standardPrefix='标准模式参考（本局互动能力按上述蓝框替换）：';
// These two generated lines repeat numbers/icons already shown above the text.
// Keep every card-specific effect; never shorten one by cutting off a sentence.
function printedEffect(text:string){return !text.startsWith('支付印刷费用')&&!text.startsWith('本牌提供的图标：')}
export function cardInformation(card:ReferenceCard){
 const peaceful=card.displayMode==='peaceful';
 const replacements=peaceful?card.rules.filter(text=>text.startsWith('本局和平模式：')).map(text=>text.replace('本局和平模式：','')):[];
 const facts=card.facts as Record<string,any>;
 let reefIndex=0,ordinaryIndex=0;
 const effects=card.rules.map(text=>text.startsWith(standardPrefix)?text.slice(standardPrefix.length):text)
  .filter(text=>printedEffect(text)&&!text.startsWith('本局和平模式：'))
  .map(text=>{
   const reef=text.startsWith('珊瑚能力：'),ordinary=text.startsWith('普通能力：');
   if(!reef&&!ordinary)return text;
   const ability=reef?facts.reefDwellerEffects?.[reefIndex++]:facts.abilities?.[ordinaryIndex++];
   const definition=(reef?facts.reefDefinitions:facts.abilityDefinitions)?.find((d:any)=>d.type===ability?.type);
   const prefix=reef?'珊瑚能力':'普通能力';
   return definition?.nameZh?text.replace(prefix+'：',`${prefix} · ${definition.nameZh}${typeof ability.value==='number'?' '+ability.value:''}：`):text;
  });
 const tags=Object.entries(card.tags.reduce<Record<string,number>>((all,tag)=>{all[tag]=(all[tag]||0)+1;return all},{}));
 return {effects,replacements,tags};
}
