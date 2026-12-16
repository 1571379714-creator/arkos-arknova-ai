import type {ReferenceCard} from './reference-types';

export type ReferenceArt = {
 key:string;src:string;kind:string;x:number;y:number;width:number;height:number;
 imageWidth:number;imageHeight:number;printedBadges:boolean;
};

// Local import manifest verified against the downloaded files. Unsupported IDs
// deliberately use the original illustration instead of a different card.
const animalIds=new Set([341,...Array.from({length:160},(_,i)=>401+i)]);
const sponsorIds=new Set(Array.from({length:82},(_,i)=>201+i));

export function referenceArt(card:ReferenceCard):ReferenceArt|null {
 if(!/^\d{3}$/.test(card.id))return null;
 const id=Number(card.id),prefix='/reference-cards';
 const art=(src:string,width:number,height:number,imageWidth=width,imageHeight=height,x=0,y=0,printedBadges=false):ReferenceArt=>({key:`${card.set}:${card.kind}:${card.id}:${src}`,src,kind:card.kind,x,y,width,height,imageWidth,imageHeight,printedBadges});
 if(card.kind==='animal'&&(animalIds.has(id)||id===561))return art(`${prefix}/animals/${id===561?'341':card.id}.jpg`,377,301);
 if(card.kind==='sponsor'&&sponsorIds.has(id)){
  const width=id===281?744:745,height=id===281?1039:1040;
  if(id===250&&card.set==='marine'){
   // The source scan is the base card. Reuse the photo below its printed icons.
   return art(`${prefix}/sponsors/250.jpg`,width,400,width,height,0,166);
  }
  return art(`${prefix}/sponsors/${card.id}.jpg`,width,566,width,height,0,0,true);
 }
 if((card.kind==='project'||card.kind==='baseProject')&&id>=133&&id<=139){
  return art(`${prefix}/projects/${id}.webp`,344,241,344,480,0,0,true);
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
