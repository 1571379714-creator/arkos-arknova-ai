import type {ReferenceCard} from './reference-types';
type Ability={type:string;value?:number|string};
type AnimalModeFacts={abilities?:Ability[];peacefulAlternatives?:{normal:Ability;replacement:Ability}[]};
export function effectiveAbilities(card:ReferenceCard|undefined,peaceful:boolean):Ability[]{
 const facts=card?.facts as AnimalModeFacts|undefined;
 return (facts?.abilities||[]).map(a=>peaceful?facts?.peacefulAlternatives?.find(b=>b.normal.type===a.type&&b.normal.value===a.value)?.replacement||a:a);
}
export function peacefulCard(card:ReferenceCard):ReferenceCard{
 const facts=card.facts as AnimalModeFacts;
 if(!facts.peacefulAlternatives?.length)return card;
 const descriptions=card.notes.filter(n=>n.startsWith('单人或开局已约定的和平模式：'));
 return {...card,displayMode:'peaceful',rules:[...descriptions.map(n=>n.replace('单人或开局已约定的和平模式：','本局和平模式：')),...card.rules.map(n=>n.startsWith('支付')?n:'标准模式参考（本局互动能力按上述蓝框替换）：'+n)]};
}
