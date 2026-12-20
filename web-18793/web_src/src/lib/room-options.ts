import type {GameOptions} from './map-types';
import type {State} from './types';

// Compare settings by their meaning, including the server's null random maps.
export function roomOptionsKey(o:GameOptions):string {
 const random=o.mapMode==='random';
 return JSON.stringify([o.ruleset,!!o.peaceful,[...(o.promoPacks||[])].sort(),
  o.ruleset==='marine'?o.actionCards:'base',o.mapMode,
  random?[]:(o.maps||[]),
  random?[...(o.mapPool||[])].sort():[],
  random?!!o.allowDuplicateMaps:false]);
}

export const GEN4_BUDGET_OPTIONS=[
 {value:'low',label:'low · 0-sim 直出 (Arkos 2.0 4.5B + V_obs)'},
 {value:'medium',label:'medium · v4.3-Light + BeliefNet V1'},
 {value:'high',label:'high · v4.3-Fast + BeliefNet V1 (2.5s cap)'},
 {value:'max',label:'max · v4.3-Pro + BeliefNet V1'},
 {value:'ultra',label:'ultra · v4.3-Titan + BeliefNet V1 (4.5B 旗舰)'},
] as const;

export const GEN4_BUDGET_OPTIONS_CPU=[
 {value:'low',label:'low · 0-sim 直出 (Arkos 2.0 4.5B + V_obs)'},
 {value:'medium',label:'medium · v4.3-Light + BeliefNet V1 (CPU 可用)'},
 {value:'high',label:'high · v4.3-Fast + BeliefNet V1 (CPU)'},
 {value:'max',label:'max · v4.3-Pro + BeliefNet V1 (CPU 慢棋)'},
 {value:'ultra',label:'ultra · v4.3-Titan + BeliefNet V1 (CPU 深度)'},
] as const;

export function gen4BudgetOptions(compute?:string) {
 return compute==='cpu'?GEN4_BUDGET_OPTIONS_CPU:GEN4_BUDGET_OPTIONS;
}

export const STANDARD_BUDGET_OPTIONS=[
 {value:'fast',label:'快速 (~0.02s · Arkos 1.9 直出)'},
 {value:'standard',label:'标准 (~0.4–1.1s · MacroSearch v4.3 / v4.3-MP)'},
 {value:'deep',label:'深度 (~0.8–1.5s · MacroSearch v4.3 / v4.3-MP Ultra)'},
] as const;

export const COMPUTE_MODE_OPTIONS=[
 {value:'gpu',label:'GPU boost (CUDA / ROCm)'},
 {value:'cpu',label:'纯 CPU'},
] as const;

export const ARKOS20_MAP_IDS=new Set([
 '0','a','1a','2a','3a','4a','5a','6a','7a','8a',
 '1','2','3','4','5','6','7','8','t1','9','10','11','12','13','14',
]);

function isArkos20MapId(id:string|undefined):boolean {
 const s=String(id||'0').trim().toLowerCase().replace(/^map|^plan/,'');
 return ARKOS20_MAP_IDS.has(s);
}

export function isGen4TitanEligible(capacity:number,options?:GameOptions|null,state?:State|null):boolean {
 const n=state?.players?.length||capacity;
 if(n!==2)return false;
 const ruleset=state?.ruleset||options?.ruleset;
 if(ruleset!=='marine')return false;
 const peaceful=state?.options?.peaceful??options?.peaceful??false;
 if(peaceful)return false;
 const actionCards=state?.options?.actionCards??options?.actionCards??(state?.actionDraft?'draft':'base');
 if(actionCards!=='draft')return false;
 if(state?.players?.length===2) {
  return state.players.every(pl=>isArkos20MapId(pl.mapId));
 }
 if(!options)return false;
 if(options.mapMode==='random') {
  const pool=options.mapPool||[];
  return pool.length>0&&pool.every(m=>isArkos20MapId(m));
 }
 const maps=options.maps||[];
 return isArkos20MapId(maps[0])&&isArkos20MapId(maps[1]);
}

export function normalizeBudgetForMode(raw:string|undefined,gen4Eligible:boolean):string {
 const v=String(raw||'').trim().toLowerCase();
 if(gen4Eligible) {
  if(v==='low'||v==='fast')return 'low';
  if(v==='medium')return 'medium';
  if(v==='high'||v==='standard')return 'high';
  if(v==='max')return 'max';
  return 'ultra';
 }
 if(v==='low'||v==='fast')return 'fast';
 if(v==='medium'||v==='high'||v==='standard')return 'standard';
 return 'deep';
}
