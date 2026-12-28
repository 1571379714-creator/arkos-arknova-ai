import type {ReferenceCard} from './reference-types';

export type ReferenceCrop = {x:number;y:number;width:number;height:number};
export type ReferenceArt = {
 key:string;src:string;kind:string;x:number;y:number;width:number;height:number;
 imageWidth:number;imageHeight:number;printedBadges:boolean;printedBottom:boolean;
 bodyCrop?:ReferenceCrop;
};

// Local import manifest verified against the downloaded files. Unsupported IDs
// deliberately use the original illustration instead of a different card.
const animalIds=new Set([341,561,...Array.from({length:160},(_,i)=>401+i)]);
const sponsorIds=new Set(Array.from({length:82},(_,i)=>201+i));
const marineSponsorIds=new Set([207,208,226,250,261,262]);

export function referenceArt(card:ReferenceCard):ReferenceArt|null {
 if(!/^\d{3}$/.test(card.id))return null;
 const id=Number(card.id),prefix='/reference-cards';
 const art=(src:string,width:number,height:number,imageWidth=width,imageHeight=height,x=0,y=0,printedBadges=false,printedBottom=printedBadges,bodyCrop?:ReferenceCrop):ReferenceArt=>({key:`${card.set}:${card.kind}:${card.id}:${src}`,src,kind:card.kind,x,y,width,height,imageWidth,imageHeight,printedBadges,printedBottom,bodyCrop});
 if(card.kind==='animal'&&animalIds.has(id))return art(`${prefix}/animals/${card.id}.jpg`,377,301);
 if(card.kind==='sponsor'&&sponsorIds.has(id)){
  const width=id===281?744:745,height=id===281?1039:1040;
  const src=card.set==='marine'&&marineSponsorIds.has(id)?`${prefix}/sponsors/marine/${card.id}.jpg`:`${prefix}/sponsors/${card.id}.jpg`;
  return art(src,width,566,width,height,0,0,true,true);
 }
 if((card.kind==='project'||card.kind==='baseProject')&&id>=133&&id<=139){
  const bodyCrop=id===133?{x:4,y:349,width:336,height:127}:{x:4,y:323,width:336,height:155};
  return art(`${prefix}/projects/${id}.webp`,344,241,344,480,0,0,true,false,bodyCrop);
 }
 if((card.kind==='project'||card.kind==='baseProject')&&id>=101&&id<=132){
  const index=id-101;
  return art(`${prefix}/projects.jpg`,377,266,2262,1596,(index%6)*377,Math.floor(index/6)*266);
 }
 if(card.kind==='endgame'&&id>=1&&id<=17){
  const second=id>=12,index=second?id-12:id-1;
  return art(`${prefix}/${second?'objectives2':'objectives'}.jpg`,377,242,1885,726,(index%5)*377,Math.floor(index/5)*242);
 }
 return null;
}

const fullCardMarineZh=new Set(['131']);
const fullCardMarineEn=new Set(['131','250','001','003','005','008','010','011']);

export function fullCardImageSrc(card:ReferenceCard,loc:'zh'|'en'):string|null {
 if(card.kind==='action'||!/^\d{3}$/.test(card.id))return null;
 const id=card.id==='341'?'561':card.id;
 const n=Number(id);
 const supported=(card.kind==='animal'&&animalIds.has(n))
  ||(card.kind==='sponsor'&&sponsorIds.has(n))
  ||((card.kind==='project'||card.kind==='baseProject')&&n>=101&&n<=139)
  ||(card.kind==='endgame'&&n>=1&&n<=17);
 if(!supported)return null;
 if(card.set==='marine'){
  if(loc==='zh'&&fullCardMarineZh.has(id))return `/card-images/cards/zh/marine/${id}.webp`;
  if(loc==='en'&&fullCardMarineEn.has(id))return `/card-images/cards/en/marine/${id}.webp`;
 }
 return `/card-images/cards/${loc}/${id}.webp`;
}

export function actionCardImageSrc(kind:string,variant:number,upgraded:boolean,loc:'zh'|'en'):string {
 return `/card-images/actions/${loc}/${kind}_${variant}_${upgraded?2:1}.webp`;
}
