import type {Hex,Player} from './types';
import type {ReferenceCard} from './reference-types';
import type {MapDefinition} from './map-types';

export type HousingFacts={size?:number;water?:number;rock?:number;canBeInStandardEnclosure?:boolean;specialEnclosures?:{type:string;capacity:number}[];abilities?:{type:string;value?:number}[]};
export type SourceChoice={ready:boolean;enclosures?:number[];sourceAllocation?:Record<number,number>};
export type HousingBoard=(Hex&{terrain:string})[];
export type HousingBuilding=Player['enclosures'][number];
export const housingFamily=(kind:string)=>['small_aquarium','large_aquarium','tunnel'].includes(kind)?'aquarium':kind;
export const housingCapacity:Record<string,number>={small_aquarium:2,large_aquarium:5,tunnel:2,reptile_house:7,large_bird_aviary:5,petting_zoo:3};
export const housingFacts=(card:ReferenceCard|undefined|null):HousingFacts=>card?.kind==='animal'?(card.facts as HousingFacts):{};
export const usedCapacity=(building:Player['enclosures'][number])=>Object.values(building.spaces||{}).reduce((total,n)=>total+n,0);
export function capacityOptions(buildings:Player['enclosures'],family:string,remove=false,exclude=0){
 return buildings.filter(b=>b.id!==exclude&&housingFamily(b.kind)===family).map(b=>{const used=usedCapacity(b),capacity=housingCapacity[b.kind]||0;return {...b,used,capacity,limit:remove?used:Math.max(0,capacity-used)}});
}
const same=(a:Hex,b:Hex)=>a.q===b.q&&a.r===b.r;
const adjacent=(a:Hex,b:Hex)=>Math.abs(a.q-b.q)+Math.abs(a.r-b.r)+Math.abs(a.q+a.r-b.q-b.r)===2;
const contains=(cells:Hex[],cell:Hex)=>cells.some(h=>same(h,cell));
const directions:Hex[]=[{q:1,r:0},{q:0,r:1},{q:-1,r:1},{q:-1,r:0},{q:0,r:-1},{q:1,r:-1}];
export function liveTerrain(player:Player,cell:HousingBoard[number]){
 const covering=player.enclosures.find(b=>contains(b.cells,cell));
 return covering&&!(covering.kind==='tunnel'&&cell.terrain==='water')?'land':cell.terrain;
}
export function animalTerrainSatisfied(player:Player,board:HousingBoard,animal:ReferenceCard,building:HousingBuilding){
 if(player.played.includes('219'))return true;
 const facts=housingFacts(animal);
 const neighbors=(terrain:string)=>board.filter(c=>liveTerrain(player,c)===terrain&&building.cells.some(h=>adjacent(h,c))).length;
 return neighbors('water')>=(facts.water||0)&&neighbors('rock')>=(facts.rock||0);
}
export function effectiveEnclosureSize(player:Player,board:HousingBoard,building:HousingBuilding,map?:MapDefinition){
 let n=building.cells.length;
 if(building.kind==='enclosure'&&n===3&&player.played.includes('272')&&building.cells.some(h=>directions.some(d=>!board.some(c=>c.q===h.q+d.q&&c.r===h.r+d.r))))n+=2;
 const special=map?.mapSpecialAbility;
 if(building.kind==='enclosure'&&special?.id==='outdoor_areas'&&special.cell&&building.cells.some(h=>adjacent(h,{q:special.cell![0],r:special.cell![1]})))return n+2;
 return n;
}
export function eligibleSpecialOptions(player:Player,board:HousingBoard,animal:ReferenceCard,family:string,remove=false,exclude=0){
 return capacityOptions(player.enclosures,family,remove,exclude).filter(b=>animalTerrainSatisfied(player,board,animal,b));
}
export function eligibleHousing(player:Player,board:HousingBoard,animal:ReferenceCard,map?:MapDefinition){
 const facts=housingFacts(animal);
 return player.enclosures.filter(b=>{
  if(!animalTerrainSatisfied(player,board,animal,b))return false;
  if(b.kind==='enclosure')return !!facts.canBeInStandardEnclosure&&!b.animal&&effectiveEnclosureSize(player,board,b,map)>=(facts.size||0);
  const need=facts.specialEnclosures?.find(sp=>sp.type===housingFamily(b.kind))?.capacity;
  if(need===undefined)return false;
  const options=eligibleSpecialOptions(player,board,animal,housingFamily(b.kind));
  return need===0||options.reduce((sum,o)=>sum+o.limit,0)>=need&&options.some(o=>o.id===b.id&&o.limit>0);
 });
}
export function flockEligible(player:Player,animal:ReferenceCard,playedCards:ReferenceCard[]){
 const flock=housingFacts(animal).abilities?.find(a=>a.type==='flock_animal');
 return !!flock&&playedCards.some(c=>player.played.includes(c.id)&&c.kind==='animal'&&c.tags.includes('herbivore')&&(housingFacts(c).size||0)>=(flock.value||0));
}
export function animalSourceOptions(player:Player,board:HousingBoard,animal:ReferenceCard,exclude=0,map?:MapDefinition){
 const facts=housingFacts(animal);
 const families=(facts.specialEnclosures||[]).map(sp=>{
  const options=eligibleSpecialOptions(player,board,animal,sp.type,true,exclude).filter(b=>sp.capacity===0||b.used>0);
  return {...sp,options,total:options.reduce((sum,b)=>sum+b.used,0)};
 }).filter(f=>f.options.length>0&&f.total>=f.capacity);
 if(families.length){
  const family=families[0];
  const auto:SourceChoice=families.length>1?{ready:false}:family.capacity===0?{ready:true}:family.options.length===1?{ready:true,sourceAllocation:{[family.options[0].id]:family.capacity}}:{ready:false};
  return {families,standards:[] as HousingBuilding[],auto,reason:auto.ready?'':'请选择要释放的特殊馆容量。'};
 }
 const occupied=player.enclosures.filter(b=>b.kind==='enclosure'&&!!b.animal&&effectiveEnclosureSize(player,board,b,map)>=(facts.size||0));
 const strict=occupied.filter(b=>animalTerrainSatisfied(player,board,animal,b));
 const candidates=strict.length?strict:occupied;
 const smallest=candidates.length?Math.min(...candidates.map(b=>effectiveEnclosureSize(player,board,b,map))):0;
 const standards=candidates.filter(b=>effectiveEnclosureSize(player,board,b,map)===smallest);
 const auto:SourceChoice=standards.length===1?{ready:true,enclosures:[standards[0].id]}:standards.length===0?{ready:true}:{ready:false};
 return {families,standards,auto,reason:auto.ready?'':'请选择要翻空的最小合格标准饲养区。'};
}
export function sourceCommand(choice:SourceChoice){const {ready,...command}=choice;return command}
