import type {Hex} from './types';

// Integer vertices cancel shared edges exactly, leaving one outer fence.
const corners=[[2,0],[1,1],[-1,1],[-2,0],[-1,-1],[1,-1]];
const key=(p:number[])=>p.join(',');
const screen=(p:number[],radius:number)=>`${p[0]*radius/2},${p[1]*radius*Math.sqrt(3)/2}`;
export const hexCenter=(h:Hex,radius=30)=>({x:h.q*radius*1.5,y:(h.r+h.q/2)*radius*Math.sqrt(3)});
export function hexOutline(cells:Hex[],radius=30):string {
 const edges=new Map<string,{from:number[];to:number[]}>();
 for(const h of cells){
  const vertices=corners.map(([x,y])=>[3*h.q+x,2*h.r+h.q+y]);
  for(let i=0;i<6;i++){
   const from=vertices[i],to=vertices[(i+1)%6],forward=key(from)+'/'+key(to),reverse=key(to)+'/'+key(from);
   if(edges.has(reverse))edges.delete(reverse);else edges.set(forward,{from,to});
  }
 }
 const next=new Map([...edges.values()].map(e=>[key(e.from),e]));
 const paths:string[]=[];
 while(next.size){
  const start=next.values().next().value!;let edge=start;
  let path='M'+screen(start.from,radius);
  do{path+='L'+screen(edge.to,radius);next.delete(key(edge.from));const following=next.get(key(edge.to));if(!following)break;edge=following;}while(edge!==start);
  paths.push(path+'Z');
 }
 return paths.join(' ');
}
export function hexLabelCell(cells:Hex[]):Hex {
 const middle=cells.reduce((p,h)=>({q:p.q+h.q/cells.length,r:p.r+h.r/cells.length}),{q:0,r:0});
 const distance=(h:Hex)=>(h.q-middle.q)**2+(h.r-middle.r)**2+(h.q+h.r-middle.q-middle.r)**2;
 return cells.reduce((best,h)=>distance(h)<distance(best)?h:best,cells[0]||{q:0,r:0});
}
