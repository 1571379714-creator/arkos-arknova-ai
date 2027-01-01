import type {GameOptions} from './map-types';
import type {BudgetTierInfo,GpuLockInfo,StagingActiveModel,StagingInfoResponse,State} from './types';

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
 {value:'low',label:'low · 无搜索 (Arkos 1.8 直出)'},
 {value:'medium',label:'medium · macrofast (<0.05s/步 · 瞬出)'},
 {value:'high',label:'high · macropro (~0.3–0.6s/步)'},
 {value:'max',label:'max · studentT_v64 (~0.8–1.5s/步)'},
 {value:'ultra',label:'ultra · Gen4_Titan (~1–2s/步 · 完全实时)'},
] as const;

export const GEN4_BUDGET_OPTIONS_CPU=[
 {value:'low',label:'low · 无搜索 (Arkos 1.8 直出)'},
 {value:'medium',label:'medium · macrofast (约 0.5–1.5s/步 · 可用)'},
 {value:'high',label:'high · macropro (约 10–20s/步)'},
 {value:'max',label:'max · studentT_v64 (约 30–60s/步)'},
 {value:'ultra',label:'ultra · Gen4_Titan (约 40–90s/步 · 慢棋)'},
] as const;

export const U19_BUDGET_OPTIONS=[
 {value:'low',label:'low · 无搜索 (Arkos 1.9 Pure-MC V_obs)'},
 {value:'medium',label:'medium · v4.3 / v4.3-MP Shallow (<0.05s/步 · 瞬出)'},
 {value:'high',label:'high · v4.3 / v4.3-MP Standard (~0.3–0.6s/步)'},
 {value:'max',label:'max · v4.3 / v4.3-MP Verify (~0.8–1.5s/步)'},
 {value:'ultra',label:'ultra · v4.3 / v4.3-MP Deep (~1–2s/步 · 完全实时)'},
] as const;

export const U19_BUDGET_OPTIONS_CPU=[
 {value:'low',label:'low · 无搜索 (Arkos 1.9 Pure-MC V_obs)'},
 {value:'medium',label:'medium · v4.3 / v4.3-MP Shallow (约 0.5–1.5s/步 · 可用)'},
 {value:'high',label:'high · v4.3 / v4.3-MP Standard (约 2–6s/步 · 6s cap)'},
 {value:'max',label:'max · v4.3 / v4.3-MP Verify (约 10–30s/步)'},
 {value:'ultra',label:'ultra · v4.3 / v4.3-MP Deep (约 25–60s/步 · 慢棋)'},
] as const;

export const ARKOS20_BUDGET_OPTIONS=[
 {value:'low',label:'low · 0-sim 直出 (Arkos 2.2 1.80B + V_obs v2)'},
 {value:'medium',label:'medium · v10-Light (~0.08–0.2s/步)'},
 {value:'high',label:'high · v10-Fast (2.5s cap) (~0.2–0.6s/步)'},
 {value:'max',label:'max · v10-Pro (~0.4–1.0s/步)'},
 {value:'ultra',label:'ultra · v10-Apex (1.80B 旗舰) (~0.8–1.8s/步)'},
] as const;

export const ARKOS20_BUDGET_OPTIONS_CPU=[
 {value:'low',label:'low · 0-sim 直出 (Arkos 2.2 1.80B + V_obs v2) (<0.1s/步)'},
 {value:'medium',label:'medium · v10-Light (约 0.5–1.5s/步 · 6核可用)'},
 {value:'high',label:'high · v10-Fast (约 2–6s/步 · 6核上限)'},
 {value:'max',label:'max · v10-Pro (约 6–18s/步 · 6核)'},
 {value:'ultra',label:'ultra · v10-Apex (约 12–30s/步 · 6核慢棋)'},
] as const;

export const STANDARD_BUDGET_OPTIONS=U19_BUDGET_OPTIONS;

export const COMPUTE_MODE_OPTIONS=[
 {value:'gpu',label:'GPU 加速（宿主机 GPU）'},
 {value:'cpu',label:'纯 CPU'},
] as const;

export const ARKOS18_MAP_IDS=new Set(['0','a','1a','2a','3a','4a','5a','6a','7a','8a']);
export const ARKOS20_MAP_IDS=new Set([
 '0','a',
 '1a','2a','3a','4a','5a','6a','7a','8a',
 '1','2','3','4','5','6','7','8',
 't1','9','10','11','12','13','14',
]);
const ALLOWED_BUDGET_VALUES=new Set(['low','medium','high','max','ultra']);

export interface RuntimeBudgetPreset {
 value:string;
 label?:string;
 cpuLabel?:string;
 description?:string;
}

export interface RuntimeActiveModels {
 p2MarineDraftAll25?:StagingActiveModel;
 twoPlayerMarineDraft?:StagingActiveModel;
 universal?:StagingActiveModel;
 p2?:string;
 mp?:string;
 model2p?:string;
 modelMp?:string;
 searchEngine?:string;
}

export interface RuntimeHealthMetadata {
 backendId?:string;
 bot?:{id?:string;name?:string;warning?:string};
 features?:Record<string,boolean>;
 hintSupportsBudget?:boolean;
 hintQueryParams?:string[];
 active_model_2p?:string;
 active_model_mp?:string;
 search_engine?:string;
 activeModels?:RuntimeActiveModels;
 budgetTiers?:BudgetTierInfo[];
 budget_presets?:RuntimeBudgetPreset[];
 budgetPresets?:RuntimeBudgetPreset[];
 engines?:string[];
 botPolicies?:Record<string,string[]>;
 pythonWorkerReady?:boolean;
 u180Ready?:boolean;
 gpuLocked?:boolean;
 gpuLockInfo?:GpuLockInfo|null;
 effectiveDefaultCompute?:'gpu'|'cpu';
 hasHipGraph?:boolean;
}

export interface ActiveModelSummary {
 isArkos20:boolean;
 modelLabel:string;
 searchLabel:string;
 badgeText:string;
 is2PAllMaps:boolean;
}

let cachedMeta:RuntimeHealthMetadata|null=null;
let cachedMetaAt=0;
let inFlightMeta:Promise<RuntimeHealthMetadata>|null=null;
const META_TTL_MS=15_000;
const metaListeners=new Set<(meta:RuntimeHealthMetadata)=>void>();
let metaPollTimer:ReturnType<typeof setInterval>|null=null;
let metaVisListener:(()=>void)|null=null;

function notifyBackendMeta(meta:RuntimeHealthMetadata):void {
 for(const listener of metaListeners) {
  try {
   listener(meta);
  } catch {
   /* ignore listener error */
  }
 }
}

function ensureBackendMetaPolling():void {
 if(typeof window==='undefined')return;
 if(metaPollTimer===null) {
  metaPollTimer=setInterval(()=>{
   if(typeof document!=='undefined'&&document.visibilityState==='hidden')return;
   void fetchBackendMeta(true).catch(()=>{});
  },META_TTL_MS);
 }
 if(metaVisListener===null&&typeof document!=='undefined') {
  metaVisListener=()=>{
   if(document.visibilityState==='visible') {
    void fetchBackendMeta(true).catch(()=>{});
   }
  };
  document.addEventListener('visibilitychange',metaVisListener);
 }
}

function teardownBackendMetaPollingIfIdle():void {
 if(metaListeners.size>0)return;
 if(metaPollTimer!==null) {
  clearInterval(metaPollTimer);
  metaPollTimer=null;
 }
 if(metaVisListener!==null&&typeof document!=='undefined') {
  document.removeEventListener('visibilitychange',metaVisListener);
  metaVisListener=null;
 }
}

/**
 * Subscribes to live `/api/health` + `/api/staging-info` updates with shared 15s polling
 * and `visibilitychange` refresh so `gpuLocked` changes propagate automatically without reload.
 */
export function subscribeBackendMeta(
 listener:(meta:RuntimeHealthMetadata)=>void,
 opts?:{forceImmediate?:boolean},
):()=>void {
 metaListeners.add(listener);
 if(cachedMeta) {
  try {
   listener(cachedMeta);
  } catch {
   /* ignore */
  }
 }
 ensureBackendMetaPolling();
 void fetchBackendMeta(opts?.forceImmediate??false).catch(()=>{});
 return ()=>{
  metaListeners.delete(listener);
  teardownBackendMetaPollingIfIdle();
 };
}

export function getCachedBackendMeta():RuntimeHealthMetadata|null {
 return cachedMeta;
}

export function isGpuLocked(meta?:RuntimeHealthMetadata|null):boolean {
 if(!meta)return false;
 if(meta.gpuLocked===true)return true;
 if(meta.effectiveDefaultCompute==='cpu')return true;
 return false;
}

export function getDefaultComputeMode(meta?:RuntimeHealthMetadata|null):'gpu'|'cpu' {
 if(isGpuLocked(meta))return 'cpu';
 if(meta?.effectiveDefaultCompute==='gpu')return 'gpu';
 if(meta?.effectiveDefaultCompute==='cpu')return 'cpu';
 return isArkos20Backend(meta)?'gpu':'cpu';
}

export function isHipGraphActive(meta?:RuntimeHealthMetadata|null,eliteEligible=false,compute?:string):boolean {
 if(compute==='cpu'||isGpuLocked(meta))return false;
 if(meta?.hasHipGraph===false)return false;
 if(eliteEligible) {
  const p2=getP2ModelInfo(meta);
  if(p2?.hasHipGraph===false)return false;
  return meta?.hasHipGraph===true||p2?.hasHipGraph===true;
 }
 const uni=meta?.activeModels?.universal;
 if(uni?.hasHipGraph===true)return true;
 return false;
}

/**
 * Single-flight cached fetch merging `GET /api/health` and `GET /api/staging-info`.
 * Safely falls back to empty metadata if either request fails (never throws).
 */
export async function fetchBackendMeta(force=false):Promise<RuntimeHealthMetadata> {
 if(cachedMeta&&!force&&(Date.now()-cachedMetaAt)<META_TTL_MS)return cachedMeta;
 if(inFlightMeta&&!force)return inFlightMeta;
 const promise=(async()=>{
  const [healthRes,stagingRes]=await Promise.allSettled([
   fetch('/api/health').then(r=>r.ok?r.json():null),
   fetch('/api/staging-info').then(r=>r.ok?r.json() as Promise<StagingInfoResponse>:null),
  ]);
  const h=healthRes.status==='fulfilled'&&healthRes.value?healthRes.value as Record<string,unknown>:null;
  const st=stagingRes.status==='fulfilled'&&stagingRes.value?stagingRes.value as StagingInfoResponse:null;
  const gpuLocked=typeof st?.gpuLocked==='boolean'?st.gpuLocked:(typeof h?.gpuLocked==='boolean'?h.gpuLocked:undefined);
  const gpuLockInfo=(st?.gpuLockInfo!==undefined?st.gpuLockInfo:(h?.gpuLockInfo as GpuLockInfo|null|undefined))??null;
  const rawDefaultCompute=st?.effectiveDefaultCompute??(typeof h?.effectiveDefaultCompute==='string'?h.effectiveDefaultCompute:undefined);
  const effectiveDefaultCompute=rawDefaultCompute==='cpu'||rawDefaultCompute==='gpu'?rawDefaultCompute:(gpuLocked===true?'cpu':undefined);
  const hasHipGraph=typeof st?.hasHipGraph==='boolean'?st.hasHipGraph:(typeof h?.hasHipGraph==='boolean'?h.hasHipGraph:undefined);
  const pythonWorkerReady=typeof st?.pythonWorkerReady==='boolean'?st.pythonWorkerReady:(typeof h?.pythonWorkerReady==='boolean'?h.pythonWorkerReady:undefined);
  const u180Ready=typeof st?.u180Ready==='boolean'?st.u180Ready:(typeof h?.u180Ready==='boolean'?h.u180Ready:undefined);
  const merged:RuntimeHealthMetadata={
   ...(h as Partial<RuntimeHealthMetadata>),
   backendId:st?.backendId??(typeof h?.backendId==='string'?h.backendId:undefined),
   features:h?.features&&typeof h.features==='object'?h.features as Record<string,boolean>:undefined,
   hintSupportsBudget:st?.hintSupportsBudget??Boolean((h?.features as Record<string,boolean>|undefined)?.hintBudgetLink),
   hintQueryParams:st?.hintQueryParams,
   activeModels:st?.activeModels??((h?.activeModels as RuntimeActiveModels|undefined)),
   budgetTiers:st?.budgetTiers,
   engines:st?.engines,
   botPolicies:st?.botPolicies,
   pythonWorkerReady,
   u180Ready,
   gpuLocked,
   gpuLockInfo,
   effectiveDefaultCompute,
   hasHipGraph,
  };
  if(h||st){cachedMeta=merged;cachedMetaAt=Date.now();notifyBackendMeta(merged);}
  return merged;
 })();
 inFlightMeta=promise;
 try {
  return await promise;
 } finally {
  if(inFlightMeta===promise)inFlightMeta=null;
 }
}

function getP2ModelInfo(meta?:RuntimeHealthMetadata|null):StagingActiveModel|undefined {
 return meta?.activeModels?.p2MarineDraftAll25??meta?.activeModels?.twoPlayerMarineDraft;
}

export function isArkos20Backend(meta?:RuntimeHealthMetadata|null):boolean {
 if(!meta)return false;
 if(meta.features?.arkos22||meta.features?.arkos20)return true;
 if(meta.backendId&&/arkos-2\.?[02]/i.test(meta.backendId))return true;
 if(getP2ModelInfo(meta)?.id&&/arkos-2\.?[02]|1\.80b|v21fp|5\.5b|4\.?5b|3b/i.test(getP2ModelInfo(meta)!.id))return true;
 const haystack=[
  meta.activeModels?.model2p,
  meta.activeModels?.p2,
  meta.active_model_2p,
  meta.bot?.id,
  meta.bot?.name,
 ]
  .filter(Boolean)
  .join(' ')
  .toLowerCase();
 return /arkos\s*2\.?[02]|arkos2[02]|1\.80b|v21fp|5\.5b|4\.5b|3\.0b/.test(haystack);
}

function isArkos18MapId(id:string|undefined):boolean {
 return ARKOS18_MAP_IDS.has(String(id||'0').trim().toLowerCase());
}

function isArkos20MapId(id:string|undefined):boolean {
 const clean=String(id||'0').trim().toLowerCase();
 const stripped=clean.startsWith('plan')?clean.slice(4):clean==='map0'?'0':clean;
 return ARKOS20_MAP_IDS.has(stripped);
}

/**
 * Arkos 2.2 / 2.0 2P specialist eligibility: standard 2P Marine Worlds Action Draft across the 25 supported maps
 * (`0/A/1a-8a/1-8/T1/9-14`), with or without promo packs (excludes 3P/4P, base ruleset, peaceful, non-draft, and unsupported maps).
 */
export function isArkos20Eligible(capacity:number,options?:GameOptions|null,state?:State|null,meta?:RuntimeHealthMetadata|null):boolean {
 if(!isArkos20Backend(meta))return false;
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

export function isGen4TitanEligible(capacity:number,options?:GameOptions|null,state?:State|null,meta?:RuntimeHealthMetadata|null):boolean {
 if(isArkos20Backend(meta)) {
  return isArkos20Eligible(capacity,options,state,meta);
 }
 const n=state?.players?.length||capacity;
 if(n!==2)return false;
 const ruleset=state?.ruleset||options?.ruleset;
 if(ruleset!=='marine')return false;
 const peaceful=state?.options?.peaceful??options?.peaceful??false;
 if(peaceful)return false;
 const actionCards=state?.options?.actionCards??options?.actionCards??(state?.actionDraft?'draft':'base');
 if(actionCards!=='draft')return false;
 if(state?.players?.length===2) {
  return state.players.every(pl=>isArkos18MapId(pl.mapId));
 }
 if(!options)return false;
 if(options.mapMode==='random') {
  const pool=options.mapPool||[];
  return pool.length>0&&pool.every(m=>isArkos18MapId(m));
 }
 const maps=options.maps||[];
 return isArkos18MapId(maps[0])&&isArkos18MapId(maps[1]);
}

export function getActiveModelSummary(
 meta?:RuntimeHealthMetadata|null,
 capacity=2,
 options?:GameOptions|null,
 state?:State|null,
):ActiveModelSummary {
 const arkos20=isArkos20Backend(meta);
 if(arkos20) {
  const p2Eligible=isArkos20Eligible(capacity,options,state,meta);
  if(p2Eligible) {
   const info=getP2ModelInfo(meta);
   const rawName=info?.name||meta?.activeModels?.model2p||meta?.active_model_2p||'Arkos 2.2 (1.80B v21_fp) + MacroSearch v10';
   const idAndName=`${info?.id||''} ${rawName}`;
   const is22=/arkos[-_\s]*2\.?2|1\.80\s*b|v21fp/i.test(idAndName);
   const is55B=/5\.?5\s*b/i.test(idAndName);
   const is45B=/4\.?5\s*b/i.test(idAndName);
   const defaultSearch=/macrosearch\s*v10|\bv10\b/i.test(idAndName)||is22?'MacroSearch v10':'MacroSearch v4.3';
   return {
    isArkos20:true,
    modelLabel:is22?'Arkos 2.2 (1.80B · 25 图)':is55B?'Arkos 2.0 (5.5B · 25 图)':is45B?'Arkos 2.0 v4 (4.5B · 25 图)':rawName,
    searchLabel:meta?.activeModels?.searchEngine||meta?.search_engine||defaultSearch,
    badgeText:rawName,
    is2PAllMaps:true,
   };
  }
  const uni=meta?.activeModels?.universal;
  const name=uni?.name||meta?.activeModels?.modelMp||meta?.active_model_mp||'Arkos 2.2 Universal 600M + MacroSearch v10 / v10-MP';
  const uniIdAndName=`${uni?.id||''} ${name}`;
  const isU22=/arkos[-_\s]*2\.?2|v21u|u22/i.test(uniIdAndName);
  const mpSuffix=capacity>=3?'MacroSearch v10-MP (1-ply)':'MacroSearch v10';
  return {
   isArkos20:false,
   modelLabel:isU22?'Arkos 2.2 Universal 600M':'Arkos 1.9 Universal 600M',
   searchLabel:isU22?mpSuffix:'MacroSearch v4.3 / v4.3-MP',
   badgeText:name,
   is2PAllMaps:false,
  };
 }
 const eligible=isGen4TitanEligible(capacity,options,state,meta);
 if(eligible) {
  return {
   isArkos20:false,
   modelLabel:'Arkos 1.8 (2P 海洋轮抽 · 10 图)',
   searchLabel:'MacroSearch v4.3',
   badgeText:'Arkos 1.8 · MacroSearch v4.3',
   is2PAllMaps:false,
  };
 }
 return {
  isArkos20:false,
  modelLabel:'Arkos 1.9 Universal 600M',
  searchLabel:'MacroSearch v4.3 / v4.3-MP',
  badgeText:'Arkos 1.9 Universal 600M · v4.3',
  is2PAllMaps:false,
 };
}

export function gen4BudgetOptions(compute?:string) {
 return compute==='cpu'?GEN4_BUDGET_OPTIONS_CPU:GEN4_BUDGET_OPTIONS;
}

function stripHipGraphTag(ref:string):string {
 return ref
  .replace(/（\s*HIP\s*Graph\s*）/gi,'')
  .replace(/\(\s*HIP\s*Graph\s*\)/gi,'')
  .replace(/\s*·\s*HIP\s*Graph/gi,'')
  .trim();
}

function formatTierLabel(
 tier:BudgetTierInfo,
 compute:string|undefined,
 eliteEligible:boolean,
 meta?:RuntimeHealthMetadata|null,
):string {
 const base=(eliteEligible?tier.arkos20Label:tier.u19Label)||tier.arkos20Label||tier.u19Label||tier.value;
 const effectiveCpu=compute==='cpu'||isGpuLocked(meta);
 let ref=effectiveCpu?tier.cpuRef:tier.gpuRef;
 if(ref&&(!eliteEligible||!isHipGraphActive(meta,eliteEligible,effectiveCpu?'cpu':'gpu'))) {
  ref=stripHipGraphTag(ref);
 }
 return ref?`${base}（${ref}）`:base;
}

export function budgetOptionsForMode(
 compute?:string,
 eliteEligible=false,
 meta?:RuntimeHealthMetadata|null,
):readonly {readonly value:string;readonly label:string}[] {
 const effectiveCpu=compute==='cpu'||isGpuLocked(meta);
 if(meta?.budgetTiers?.length) {
  const mapped=meta.budgetTiers
   .filter(t=>ALLOWED_BUDGET_VALUES.has(String(t.value||'').toLowerCase()))
   .map(t=>({
    value:String(t.value).toLowerCase(),
    label:formatTierLabel(t,effectiveCpu?'cpu':'gpu',eliteEligible,meta),
   }));
  if(mapped.length)return mapped;
 }
 const serverPresets=meta?.budgetPresets?.length?meta.budgetPresets:meta?.budget_presets;
 if(serverPresets?.length) {
  const mapped=serverPresets
   .filter(p=>ALLOWED_BUDGET_VALUES.has(String(p.value||'').toLowerCase()))
   .map(p=>({
    value:String(p.value).toLowerCase(),
    label:(effectiveCpu?p.cpuLabel||p.label:p.label)||String(p.value),
   }));
  if(mapped.length)return mapped;
 }
 if(isArkos20Backend(meta)&&eliteEligible) {
  return effectiveCpu?ARKOS20_BUDGET_OPTIONS_CPU:ARKOS20_BUDGET_OPTIONS;
 }
 if(eliteEligible)return effectiveCpu?GEN4_BUDGET_OPTIONS_CPU:GEN4_BUDGET_OPTIONS;
 return effectiveCpu?U19_BUDGET_OPTIONS_CPU:U19_BUDGET_OPTIONS;
}

export function normalizeBudgetForMode(raw:string|undefined,_gen4Eligible=true):string {
 const v=String(raw||'').trim().toLowerCase();
 if(v==='low'||v==='fast'||v==='none'||v==='greedy')return 'low';
 if(v==='medium'||v==='light'||v==='macrofast'||v==='v10_light'||v==='v10_light_mp')return 'medium';
 if(v==='high'||v==='standard'||v==='macropro'||v==='v43_fast'||v==='v10_fast'||v==='v10_fast_mp')return 'high';
 if(v==='max'||v==='studentt_v64'||v==='v43_pro'||v==='v10_pro'||v==='v10_pro_mp')return 'max';
 return 'ultra';
}
