import type {Hex} from './types';

type BuildOption={kind:string;size:number;extra?:boolean};
// Derive the effective choice once. Do not mutate the requested kind/size from
// a reactive fallback: Svelte can then display the new choice while downstream
// shape/availability computations still hold the previous value.
export function resolveBuildSelection(kind:string,size:number,shapes:Record<string,Hex[]>,available?:BuildOption[]){
 const shape=(k:string,n:number)=>shapes[k==='enclosure'?'enclosure:'+n:k]||[];
 const requested=shape(kind,size);
 const option=available===undefined?{kind,size:requested.length}:available.find(o=>o.kind===kind&&o.size===requested.length)||available.find(o=>!o.extra)||available[0];
 if(!option)return null;
 const cells=shape(option.kind,option.size);
 return cells.length?{...option,cells}:null;
}
