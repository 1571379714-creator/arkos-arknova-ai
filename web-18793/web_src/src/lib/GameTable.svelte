<script lang="ts">
 import {restoreRoomSession} from './room-session';
 import {resolveBuildSelection} from './build-selection';
 import WorkerReserve from './WorkerReserve.svelte';
 let associationPanel='partner';
 import TurnAttention from './TurnAttention.svelte';import PublicCardHistory from './PublicCardHistory.svelte';import MatchStatistics from './MatchStatistics.svelte';
 import FullCoverageReward from './FullCoverageReward.svelte';
 import VisualStyleSwitch from './VisualStyleSwitch.svelte';import LocaleSwitch from './LocaleSwitch.svelte';import TrainingAssist from './TrainingAssist.svelte';
 import {locale,t,cardNameL,mapNameL,mapSummaryL,labelL,abilityNameL,trServer} from './i18n';
 import AiCoachPanel from './AiCoachPanel.svelte';
 import AiEvalBar from './AiEvalBar.svelte';
 import AiReplayCoachStrip from './AiReplayCoachStrip.svelte';
 import {aiCoach,appendSequenceStep,awaitInFlightSilentHint,cachePreHint,clearCoachState,getCachedPreHint,markExamCompromised,markExerciseCompleted,persistRoomCoachHistory,popActiveSequenceStep,pruneCoachHistoryAfterForceUndo,pushWinrateHistory,resetActiveSequence,restoreRoomCoachHistory,rollbackUndoableWinrateEntries,setLastCoachFeedback,setLastHintMeta,setLastSequenceEval,setLastWinrateDelta,setSelectedHistorySeq,setSequenceSettling,startActiveSequence,toggleExerciseShowHints,toggleRevealLastAlternative,toggleSequenceDetails,updateSequenceStepPostWinrate,updateSequenceStepRecord,type ActiveSequence,type CoachBudgetMode,type CoachMode,type CompletedSequenceEval,type SequenceStepRecord} from './ai-coach-store.svelte';
 import {buildEvalOnlyHintUrl,buildRetroactiveHintUrl,evaluatePlayerMove,evaluateSequenceStep,extractCoachTop1,extractRootWinrate,finalizeSequenceEval,formatWinrateMetric,summarizePlayerCommand} from './ai-coach-utils';
 import {getCachedBackendMeta,subscribeBackendMeta,type RuntimeHealthMetadata} from './room-options';
 import PlayerPanels from './PlayerPanels.svelte';import TurnTimer from './TurnTimer.svelte';import IrreversibleConfirm from './IrreversibleConfirm.svelte';import ForceUndoConfirm from './ForceUndoConfirm.svelte';import AppealIncome from './AppealIncome.svelte';import {appealIncomeHint} from './appeal-income';
 import {boardMotion} from './board-motion';import Journal from './Journal.svelte';
 import RevealedChoice from './RevealedChoice.svelte';
 import CopyAbilityChoice from './CopyAbilityChoice.svelte';import ActionDraftChoice from './ActionDraftChoice.svelte';import SnapChoice from './SnapChoice.svelte';import AnimalModifiers from './AnimalModifiers.svelte';import HypnosisChoice from './HypnosisChoice.svelte';
 import HeldBonusControls from './HeldBonusControls.svelte';import CapacityAllocation from './CapacityAllocation.svelte';import AnimalSourceChoice from './AnimalSourceChoice.svelte';import {capacityOptions,housingFacts,housingFamily,sourceCommand,eligibleHousing,flockEligible,animalTerrainSatisfied} from './housing';import type{SourceChoice}from'./housing';import BoostControl from './BoostControl.svelte';import EnclosureChoices from './EnclosureChoices.svelte';import PlacementControls from './PlacementControls.svelte';import DiggingChoice from './DiggingChoice.svelte';import DisplaySlot from './DisplaySlot.svelte';import PublishedProjects from './PublishedProjects.svelte';import ReconstructionChoice from './ReconstructionChoice.svelte';
 import SponsorThreeChoice from './SponsorThreeChoice.svelte';import WorkerToken from './WorkerToken.svelte';import TableSupply from './TableSupply.svelte';import ZooDevelopments from './ZooDevelopments.svelte';import ActionFace from './ActionFace.svelte';import CardTray from './CardTray.svelte';import {actionReference} from './action-card';import {cardHover,closeCardHover} from './card-hover';
 import {abilityNames} from './terminology';
 import CardRules from '$lib/CardRules.svelte';import CardHover from '$lib/CardHover.svelte';
 import ConservationTrack from './ConservationTrack.svelte';import ReputationTrack from './ReputationTrack.svelte';
 import {onMount} from 'svelte';import {liveScore} from './live-score';import UndoControls from '$lib/UndoControls.svelte';import ActionChoice from '$lib/ActionChoice.svelte';import AssociationTile from '$lib/AssociationTile.svelte';import AssociationChoices from '$lib/AssociationChoices.svelte';import CardChoices from '$lib/CardChoices.svelte';import BuildingChoice from '$lib/BuildingChoice.svelte';import SponsorExchange from '$lib/SponsorExchange.svelte';import CardLegend from '$lib/CardLegend.svelte';import ProjectStrip from '$lib/ProjectStrip.svelte';import BonusTile from '$lib/BonusTile.svelte';import AssociationBoard from '$lib/AssociationBoard.svelte';import BoardScale from '$lib/BoardScale.svelte';import MapReward from '$lib/MapReward.svelte';import type {MapDefinition} from '$lib/map-types';import Fit from '$lib/Fit.svelte';import '../routes/exercises/bga-layout.css';import './match.css';import './table-surface.css';import './compact-table.css';import './calm-table.css';import './action-dock.css';import MatchLobby from './MatchLobby.svelte';
 import {peacefulCard, effectiveAbilities} from '$lib/peaceful';
 import TableCard from '$lib/TableCard.svelte';import GameIcon from '$lib/GameIcon.svelte';import LiveZoo from '$lib/LiveZoo.svelte';
 import type {ReferenceCard,ReferenceDeck} from '$lib/reference-types';
 import type {Envelope,ExerciseState,RuntimeEffect,Hex} from '$lib/types';import {label} from '$lib/types';
 export let match=false;
 let runtimeBot:{name:string;warning?:string}|null=null;
 let backendMeta:RuntimeHealthMetadata|null=getCachedBackendMeta();
 onMount(()=>{
  const unsubMeta=subscribeBackendMeta(m=>{
   backendMeta=m;
   if(m.bot?.name)runtimeBot={name:m.bot.name,warning:m.bot.warning};
  });
  return ()=>{unsubMeta()};
 });
 let capacityAllocating=false;
 function watchCapacityAllocation(node:HTMLElement){
  const sync=()=>{const active=!!node.querySelector('.capacity-allocation');if(capacityAllocating&&!active&&s?.phase!=='ended'&&s?.phase!=='actionDraft')controlsExpanded=false;capacityAllocating=active;};
  const observer=new MutationObserver(sync);observer.observe(node,{childList:true,subtree:true});sync();
  return {destroy(){observer.disconnect();capacityAllocating=false;}};
 }
 let controlsExpanded=false;let controlsPhase='';let lobbyOpen=false;let rootAction='animals';let boost=0;let marketPicks:number[]=[];let releaseAnimal='';let viewedSeat:number|null=null;let connection='连接中';let socket:WebSocket|null=null;let reconnect:ReturnType<typeof setTimeout>|undefined;let destroyed=false;
 $: sessionKey=match?'arknova-match':'arknova-exercise';
 $: idle=!!s&&s.phase==='playing'&&s.active===s.you&&!r&&!pending&&!s.pending.length&&!s.awaitingConfirmation&&!replaying;
 $: rootCard=p?.actions.find(a=>a.kind===rootAction);
 $: rootPower=(p?.actionStrengths?.[p?.actions.findIndex(a=>a.kind===rootAction)??0]||0)+boost+(discardBoost?1:0);
 $: drawCount=(rootCard?.upgraded?[0,1,2,2,3,4]:[0,1,1,2,2,3])[Math.max(0,Math.min(5,rootPower))];
 $: exerciseSnapIdle=!match&&!!s&&!r&&!pending&&!s.pending.length&&!s.awaitingConfirmation&&s.phase==='playing'&&s.active===s.you&&!replaying&&exercise?.action==='cards'&&exercise?.mode==='snap';
 $: exerciseCardsCard=exerciseSnapIdle?p?.actions.find(a=>a.kind==='cards'):undefined;
 $: exerciseCardsPower=exerciseSnapIdle?(p?.actionStrengths?.[p?.actions.findIndex(a=>a.kind==='cards')??0]||0)+(discardBoost?1:0):0;
 $: exerciseSnapLimit=exerciseCardsCard?.variant===3&&exerciseCardsCard.upgraded&&exerciseCardsPower>=5?2:1;
 $: effectiveSnapLimit=exerciseSnapIdle?exerciseSnapLimit:rootSnapLimit;
 $: exerciseSnapSlots=exerciseSnapIdle?(marketPicks.length?marketPicks:(exercise?.suggestedSlots||[])):(exercise?.suggestedSlots);
 $: exerciseSnapReady=!exerciseSnapIdle||(Array.isArray(exerciseSnapSlots)&&exerciseSnapSlots.length>=1&&exerciseSnapSlots.length<=exerciseSnapLimit);
 $: exerciseSnapOptions=exerciseSnapIdle?(s?.display||[]).flatMap((id,i)=>{const card=find(id);return card?[{card,caption:`第 ${i+1} 槽`+(marketPicks.includes(i)?' · 已选':''),disabled:busy}]:[]}):[];
 $: exerciseSnapSelectedIds=exerciseSnapIdle?marketPicks.map(i=>s?.display?.[i]||'').filter(Boolean):[];
 $: rootPublic=(match&&idle&&rootAction==='cards'&&rootCard?.variant!==2)||exerciseSnapIdle;
 $: rootSnapNeed=rootCard?.variant===3?(rootCard.upgraded?2:3):(rootCard?.upgraded?3:5);
 $: rootSnapLimit=rootCard?.variant===3&&rootCard.upgraded&&rootPower>=5?2:1;
 $: diggingActive=!!pending&&!busy&&!replaying&&['digging','rescueDigging'].includes(r?.input?.kind||'');
 function digCard(source:'hand'|'display',id:string){if(!diggingActive||!s)return;send(source==='hand'?{kind:'choice',choice:'hand',cards:[id]}:{kind:'choice',choice:'display',slots:[s.display.indexOf(id)]})}
 function chooseRoot(kind:string){viewedSeat=null;controlsExpanded=false;if(rootAction!==kind)boost=0;rootAction=kind;marketPicks=[];error=''}
 function rootCommand(mode=''){send({kind:'action',action:rootAction,boost,discardBoost,confirmTurn,mode,slots:mode==='snap'?marketPicks:[]})}
 function pickRootPublic(id:string){const i=s!.display.indexOf(id);if(i<0)return;marketPicks=marketPicks.includes(i)?marketPicks.filter(x=>x!==i):effectiveSnapLimit===1?[i]:[...marketPicks.slice(-(effectiveSnapLimit-1)),i]}
 function remember(){if(!live)return;const saved={code:live.code,token,localTokens};localStorage.setItem(sessionKey,JSON.stringify(saved));if(match){let history:typeof saved[]=[];try{history=JSON.parse(localStorage.getItem('arknova-room-history')||'[]')}catch{}localStorage.setItem('arknova-room-history',JSON.stringify([saved,...history.filter(old=>old.code!==saved.code)].slice(0,8)))}}
 function newRoom(){if(busy)return;remember();answerConfirmation(false);forceUndoConfirm=null;lastExamSyncKey='';dismissedForceUndoNoticeId='';lastHandledForceUndoNoticeId='';clearTimeout(reconnect);if(socket){socket.onclose=null;socket.close();socket=null}resetEvalLifecycles();clearCoachState();live=null;view=null;token='';localTokens=[];viewedSeat=null;replaying=false;lobbyOpen=true;error='';selected='';picks=[];connection='连接中';localStorage.removeItem(sessionKey);const url=new URL(location.href);url.searchParams.delete('room');history.replaceState(history.state,'',url)}
 function connect(){if(!match||!live||deviceRevoked)return;clearTimeout(reconnect);if(socket){socket.onclose=null;socket.close()}const code=live.code;connection='连接中';const ws=new WebSocket((location.protocol==='https:'?'wss://':'ws://')+location.host+'/api/rooms/'+code+'/ws');socket=ws;ws.onopen=()=>{connection='已连接';ws.send(JSON.stringify({token}))};ws.onmessage=e=>{if(socket!==ws)return;try{const next:Env=JSON.parse(e.data);if(next.code!==code||next.seq<(live?.seq??-1)||sameRoomRevision(next))return;if(updateBotState(next))return;if(replaying)live=next;else accept(next)}catch{connection='同步异常'}};ws.onerror=()=>{connection='重连中'};ws.onclose=()=>{if(destroyed||socket!==ws)return;connection='重连中';void checkDeviceIdentity();if(!deviceRevoked)reconnect=setTimeout(connect,1200)}}
 function acceptRoom(d:any){deviceRevoked=false;const same=live?.code===d.room.code;token=d.token;if(d.localTokens)localTokens=d.localTokens;else if(!same)localTokens=[];accept(d.room);remember();lobbyOpen=!d.room.started;connect()}
 async function refresh(){if(!live)return;try{const next=await api('/api/rooms/'+live.code);if(sameRoomRevision(next)||updateBotState(next))return;if(replaying)live=next;else accept(next)}catch(e){error=String(e)}}
 function roomMetadata(e:Env){return JSON.stringify([e.code,e.seq,e.started,e.configRevision,e.capacity,e.you,e.isHost,e.role,e.names,e.seats,e.spectators,e.options,e.botSeats])}
 function sameRoomRevision(next:Env){return !!live&&roomMetadata(next)===roomMetadata(live)&&JSON.stringify(next.botStatus)===JSON.stringify(live.botStatus)&&JSON.stringify(next.forceUndo)===JSON.stringify(live.forceUndo)&&Boolean(next.examMode)===Boolean(live.examMode)&&Boolean(next.forceUndoUsed)===Boolean(live.forceUndoUsed)}
 function updateBotState(next:Env){if(!live||roomMetadata(next)!==roomMetadata(live))return false;live={...live,botStatus:next.botStatus,forceUndo:next.forceUndo,examMode:next.examMode,forceUndoUsed:next.forceUndoUsed};if(!replaying&&view)view={...view,botStatus:next.botStatus,forceUndo:next.forceUndo,examMode:next.examMode,forceUndoUsed:next.forceUndoUsed};return true}
 type Exercise={id:string;title:string;set:string;description:string;goal:string;action?:string;suggestedCells?:Hex[];suggestedExtraCells?:Hex[];mode?:string;suggestedSlots?:number[]};
 type Env=Envelope&{state?:ExerciseState};
 let reconstructionPlanner:ReconstructionChoice;let reconstructionPreview:{enclosures:NonNullable<typeof p>['enclosures'];picks:Hex[];choosing:boolean}|null=null;
 $: if(r?.input?.kind!=='reconstruction')reconstructionPreview=null;
 let migrationAllocation:Record<number,number>={};let migrationHousingKey='';let housingMethod='enclosure';let housingAllocation:Record<number,number>={};let housingKey='';let migrationSource:SourceChoice={ready:true};let releaseSource:SourceChoice={ready:true};let bonusBuildTarget='';let placementKey='';let freeSmallKind='kiosk';let sponsorDiscard='';let useSponsorDiscount=false;let associationExtraWorkers=0;
 const sponsorPrice=(id:string)=>find(id)?.liveValues?.level?.current??Math.max(0,Number((find(id)?.facts as any)?.level||0)-(p?.sponsorLevelDiscount||0));
 function selectCard(id:string){if(busy||replaying||blockedForCardPlay(id))return;viewedSeat=null;const next=selected===id?'':id;selected=next;useBonus='';cells=[];if(pending?.kind==='sponsorNext'&&r?.sponsorDiscountAvailable&&next){if(sponsorPrice(next)>(r.remaining||0))useSponsorDiscount=true}else{useSponsorDiscount=false}}
 function selectSponsorDiscard(id:string){sponsorDiscard=sponsorDiscard===id?'':id;selected='';cells=[]}
 function chooseSponsorFour(id:string){const c=find(id);if(!c||!s||!r||!p)return;if(id===sponsorDiscard||p.hand.includes(id)&&(!r.upgraded||!sponsorDiscard||c.kind!=='sponsor')){selectSponsorDiscard(id);return}if(c.kind==='sponsor'&&id!==sponsorDiscard&&(r.upgraded?p.hand.includes(id):s.display.includes(id)))selectCard(id)}
 let confirmTurn=true;let maps:MapDefinition[]=[];let handOpen=true;let trayTab:'hand'|'objectives'='hand';let pickerOpen=false;let exerciseQuery='';let library:ReferenceDeck|null=null;let exercises:Exercise[]=[];let live:Env|null=null;let view:Env|null=null;let localTokens:string[]=[];let token='';let busy=false;let error='';let selected='';let enclosure=1;let picks:string[]=[];let marketSlot=0;let replaying=false;let detail:ReferenceCard|null=null;
 let soundAlert=false;let hoveredCardId='';let hintHighlight:{cardIds:string[];actions:string[]}|null=null;
 let stepEvalAbortCtrl:AbortController|null=null;
 let stepEvalReqCounter=0;
 const settleAbortMap=new Map<number,Set<AbortController>>();
 let settlePendingCount=0;
 let latestSettledSeq=0;
 let sendingCommand=false;
 const seqPostWinrateCache=new Map<number,number>();
 type StepEvalContext={command:Record<string,unknown>;preLive:Env;nextRoom:Env;coachModeNow:CoachMode;budgetModeNow:CoachBudgetMode};
 const stepEvalContextMap=new Map<number,StepEvalContext>();
 function abortSettlementsForSeqs(seqs:number[]){
  for(const seq of seqs){
   const ctrls=settleAbortMap.get(seq);
   if(!ctrls)continue;
   for(const ac of ctrls)ac.abort();
   settleAbortMap.delete(seq);
  }
 }
 function resetEvalLifecycles(){
  stepEvalAbortCtrl?.abort();
  stepEvalAbortCtrl=null;
  stepEvalReqCounter+=1;
  for(const ctrls of settleAbortMap.values()){
   for(const ac of ctrls)ac.abort();
  }
  settleAbortMap.clear();
  settlePendingCount=0;
  latestSettledSeq=0;
  seqPostWinrateCache.clear();
  stepEvalContextMap.clear();
  setSequenceSettling(false);
 }
 async function backfillUnmatchedStep(step:SequenceStepRecord,code:string,seat:number,room:Env,signal:AbortSignal,forceLow=false):Promise<SequenceStepRecord>{
  if(step.matchedBy!=='unmatched'&&step.grade!=='unknown')return step;
  const ctx=stepEvalContextMap.get(step.seqAfter);
  if(!ctx)return step;
  try{
   let preHint=await awaitInFlightSilentHint(code,seat,step.seqBefore);
   if(signal.aborted||destroyed||live?.code!==code||live?.you!==seat)return step;
   if(!preHint&&room.engine==='python'){
    const retroUrl=buildRetroactiveHintUrl(code,step.seqBefore,room,ctx.coachModeNow,ctx.budgetModeNow,backendMeta,forceLow);
    const resp=await fetch(retroUrl,{method:'GET',headers:{...(token?{Authorization:`Bearer ${token}`}:{})},signal});
    if(resp.ok){
     const data=await resp.json();
     if(signal.aborted||destroyed||live?.code!==code||live?.you!==seat)return step;
     if(data&&Array.isArray(data.recommendations)&&data.recommendations.length>0){
      preHint=data;
      cachePreHint(code,seat,step.seqBefore,data);
     }
    }
   }
   if(!preHint)return step;
   const reEval=evaluateSequenceStep(ctx.command,ctx.preLive,preHint,step.seqAfter,ctx.nextRoom,find);
   const postWinrate=step.postWinrate??seqPostWinrateCache.get(step.seqAfter)??null;
   const preWinrate=reEval.preWinrate??step.preWinrate;
   const stepDelta=postWinrate!==null&&preWinrate!==null?Number((postWinrate-preWinrate).toFixed(1)):step.stepDelta;
   const merged:SequenceStepRecord={...reEval,preWinrate,postWinrate,stepDelta};
   updateSequenceStepRecord(step.seqAfter,merged);
   return merged;
  }catch{
   return step;
  }
 }
 function isMyDecision(env:Env|null|undefined):boolean{
  const st=env?.state;
  if(!env||!st||env.you<0||st.phase==='ended'||st.phase==='exerciseComplete')return false;
  if(env.botSeats?.includes(env.you))return false;
  if(st.pending?.length)return st.pending.some(q=>q.player===env.you);
  return st.active===env.you;
 }
 function sequenceTurnLabel(st:ExerciseState|undefined):string{
  if(st?.phase==='actionDraft')return '轮抽';
  if(st?.phase==='setup')return '开局';
  return `T${st?.turn??0}`;
 }
 function commitFinalizedSequence(seqSnap:ActiveSequence,endSeq:number,endWinrate:number|null,endExpectedRank:number|null,triggerReason:string,turnLabel:string,endHeadSource:string|null=null,coachModeNow:CoachMode='winrate'):CompletedSequenceEval{
  const isLatest=endSeq>=latestSettledSeq;
  if(isLatest)latestSettledSeq=endSeq;
  let prevKnownPost=seqSnap.anchorWinrate;
  const patchedSteps=seqSnap.steps.map((st,idx)=>{
   const preWinrate=st.preWinrate!==null?st.preWinrate:(idx===0||seqSnap.steps[idx-1]?.seqAfter===st.seqBefore?prevKnownPost:null);
   const cachedPost=seqPostWinrateCache.get(st.seqAfter);
   const postWinrate=cachedPost!==undefined?cachedPost:(st.postWinrate!==null?st.postWinrate:(idx===seqSnap.steps.length-1?endWinrate:null));
   if(postWinrate!==null)prevKnownPost=postWinrate;
   const stepDelta=postWinrate!==null&&preWinrate!==null?Number((postWinrate-preWinrate).toFixed(1)):st.stepDelta;
   return {...st,preWinrate,postWinrate,stepDelta};
  });
  const done=finalizeSequenceEval({...seqSnap,steps:patchedSteps},endSeq,endWinrate,endExpectedRank,triggerReason,{endHeadSource,coachMode:coachModeNow});
  if(isLatest){
   setLastSequenceEval(done);
   setSelectedHistorySeq(null);
  }
  // Keep winrate sparkline strictly isolated to `winrate` mode finalized sequences (prevent `coach` mode pollution).
  if(endWinrate!==null&&coachModeNow==='winrate'){
   const historyEval:CompletedSequenceEval={...done,steps:[...done.steps],showDetails:false};
   pushWinrateHistory({seq:endSeq,turnLabel,moveSummary:done.stepCount>1?`连走 ${done.stepCount} 步`:(done.steps[0]?.moveSummary||'上一步'),prevWinrate:done.startWinrate,nextWinrate:endWinrate,delta:done.totalDelta,grade:done.overallGrade,topLabel:done.steps[0]?.top1Label??undefined,revealed:false,coachMode:coachModeNow,sequenceEval:historyEval});
  }
  if(live?.code&&live.you>=0){
   persistRoomCoachHistory(live.code,live.you);
  }
  return done;
 }
 /**
  * Split `evalOnly` lifecycle (`RT-43`):
  * - Irreversible settlements (`crossedIrreversible=true`) run independently and are NEVER aborted by a fast
  *   subsequent reversible step; `settlePendingCount` is always decremented in `finally` so `sequenceSettling`
  *   can never deadlock `true`.
  * - Intermediate reversible steps (`crossedIrreversible=false`) only abort prior intermediate probes.
  */
 async function runEvalOnlyAfterMove(opts:{room:Env;code:string;seat:number;seqAfter:number;crossedIrreversible:boolean;triggerReason:string;turnLabel:string;seqSnap:ActiveSequence|null;coachModeNow:CoachMode}){
  const {room,code,seat,seqAfter,crossedIrreversible,triggerReason,turnLabel,seqSnap,coachModeNow}=opts;
  // RT-78: Pure Go rooms & exercise sandboxes do not support `evalOnly=1&atSeq=` (would return HTTP 409).
  if(!match||room.engine!=='python'){
   if(crossedIrreversible&&seqSnap){
    commitFinalizedSequence(seqSnap,seqAfter,null,null,triggerReason,turnLabel,null,coachModeNow);
   }
   return;
  }
  if(crossedIrreversible){
   const ac=new AbortController();
   let bucket=settleAbortMap.get(seqAfter);
   if(!bucket){bucket=new Set<AbortController>();settleAbortMap.set(seqAfter,bucket);}
   bucket.add(ac);
   settlePendingCount+=1;
   setSequenceSettling(true);
   try{
    const url=buildEvalOnlyHintUrl(code,seqAfter,room,backendMeta);
    const resp=await fetch(url,{method:'GET',headers:{...(token?{Authorization:`Bearer ${token}`}:{})},signal:ac.signal});
    if(!resp.ok)throw new Error(`evalOnly ${resp.status}`);
    const hintData=await resp.json();
    if(ac.signal.aborted||destroyed||live?.code!==code||live?.you!==seat)return;
    if(hintData?.hintMeta&&seqAfter>=latestSettledSeq)setLastHintMeta(hintData.hintMeta);
    const root=extractRootWinrate(hintData);
    if(root.winrate!==null){
     seqPostWinrateCache.set(seqAfter,root.winrate);
     updateSequenceStepPostWinrate(seqAfter,root.winrate);
     if($aiCoach.activeSequence&&$aiCoach.activeSequence.anchorSeq===seqAfter&&$aiCoach.activeSequence.anchorWinrate===null&&$aiCoach.activeSequence.steps.length===0){
      startActiveSequence(seqAfter,root.winrate,root.expectedRank,root.headSource);
     }
    }
    if(seqSnap){
     const unmatchedCount=seqSnap.steps.filter(st=>st.matchedBy==='unmatched'||st.grade==='unknown').length;
     const forceLowBackfill=unmatchedCount>=3&&(room.botCompute==='cpu'||!!backendMeta?.gpuLocked);
     const resolvedSteps:SequenceStepRecord[]=[];
     for(const st of seqSnap.steps){
      if(ac.signal.aborted||destroyed||live?.code!==code||live?.you!==seat)return;
      if(st.matchedBy==='unmatched'||st.grade==='unknown'){
       resolvedSteps.push(await backfillUnmatchedStep(st,code,seat,room,ac.signal,forceLowBackfill));
      }else{
       resolvedSteps.push(st);
      }
      stepEvalContextMap.delete(st.seqAfter);
     }
     if(ac.signal.aborted||destroyed||live?.code!==code||live?.you!==seat)return;
     const patchedSnap:ActiveSequence={...seqSnap,anchorWinrate:seqSnap.anchorWinrate??resolvedSteps[0]?.preWinrate??null,anchorHeadSource:seqSnap.anchorHeadSource??resolvedSteps[0]?.preHeadSource??null,steps:resolvedSteps};
     commitFinalizedSequence(patchedSnap,seqAfter,root.winrate,root.expectedRank,triggerReason,turnLabel,root.headSource,coachModeNow);
    }
   }catch{
    if(ac.signal.aborted||destroyed||live?.code!==code||live?.you!==seat)return;
    if(seqSnap){
     for(const st of seqSnap.steps)stepEvalContextMap.delete(st.seqAfter);
     commitFinalizedSequence(seqSnap,seqAfter,null,null,triggerReason,turnLabel,null,coachModeNow);
    }
   }finally{
    const b=settleAbortMap.get(seqAfter);
    if(b){b.delete(ac);if(b.size===0)settleAbortMap.delete(seqAfter);}
    settlePendingCount=Math.max(0,settlePendingCount-1);
    if(!destroyed)setSequenceSettling(settlePendingCount>0);
   }
   return;
  }

  // Reversible intermediate step probe (independent lane; never cancels irreversible settlements).
  stepEvalAbortCtrl?.abort();
  const ac=new AbortController();
  stepEvalAbortCtrl=ac;
  const myReq=++stepEvalReqCounter;
  try{
   const url=buildEvalOnlyHintUrl(code,seqAfter,room,backendMeta);
   const resp=await fetch(url,{method:'GET',headers:{...(token?{Authorization:`Bearer ${token}`}:{})},signal:ac.signal});
   if(!resp.ok)throw new Error(`evalOnly ${resp.status}`);
   const hintData=await resp.json();
   if(ac.signal.aborted||destroyed||live?.code!==code||live?.you!==seat)return;
   if(myReq<stepEvalReqCounter||seqAfter<latestSettledSeq)return;
   if(hintData?.hintMeta)setLastHintMeta(hintData.hintMeta);
   const root=extractRootWinrate(hintData);
   if(root.winrate!==null){
    seqPostWinrateCache.set(seqAfter,root.winrate);
    updateSequenceStepPostWinrate(seqAfter,root.winrate);
    if($aiCoach.activeSequence&&$aiCoach.activeSequence.anchorSeq===seqAfter&&$aiCoach.activeSequence.anchorWinrate===null&&$aiCoach.activeSequence.steps.length===0){
     startActiveSequence(seqAfter,root.winrate,root.expectedRank,root.headSource);
    }
   }
   // Opportunistically backfill the just-played reversible step while the player thinks about the next sub-step.
   const curStep=$aiCoach.activeSequence?.steps.find(st=>st.seqAfter===seqAfter);
   if(curStep&&(curStep.matchedBy==='unmatched'||curStep.grade==='unknown')){
    await backfillUnmatchedStep(curStep,code,seat,room,ac.signal,false);
   }
  }catch{
   /* ignore transient reversible probe error */
  }
 }
 function seqWinrateSummary(ev:CompletedSequenceEval,nPlayers:number,loc:'zh'|'en'='zh'):string{
  const endNum=ev.endWinrate!==null?`${ev.endWinrate.toFixed(1)}%`:'—';
  const deltaPart=ev.totalDelta!==null?` (${ev.totalDelta>=0?'+':''}${ev.totalDelta.toFixed(1)}%)`:'';
  const rankPart=nPlayers>=3&&ev.endExpectedRank!==null?(loc==='en'?` · Est. #${ev.startExpectedRank!==null?ev.startExpectedRank.toFixed(2)+' -> ':''}${ev.endExpectedRank.toFixed(2)}`:` · 预计第 ${ev.startExpectedRank!==null?ev.startExpectedRank.toFixed(2)+' → ':''}${ev.endExpectedRank.toFixed(2)} 名`):'';
  if(ev.startWinrate!==null&&ev.endWinrate!==null){
   return nPlayers>=3
    ? (loc==='en'?`1st ${ev.startWinrate.toFixed(1)}% -> ${endNum}${deltaPart}${rankPart}`:`夺冠 ${ev.startWinrate.toFixed(1)}% → ${endNum}${deltaPart}${rankPart}`)
    : (loc==='en'?`Winrate ${ev.startWinrate.toFixed(1)}% -> ${endNum}${deltaPart}`:`总胜率 ${ev.startWinrate.toFixed(1)}% → ${endNum}${deltaPart}`);
  }
  if(ev.endWinrate!==null)return formatWinrateMetric(ev.endWinrate,nPlayers,ev.endExpectedRank);
  return loc==='en'?'Winrate syncing...':'胜率待同步';
 }
 function shortCmdSummary(cmd:Record<string,unknown>,state?:ExerciseState):string{
  return summarizePlayerCommand(cmd,state,find);
 }
 function winrateGradeText(grade:string,loc:'zh'|'en'='zh'):string{
  if(loc==='en'){
   if(grade==='top1')return '✨ Best';
   if(grade==='good')return '✨ Good';
   if(grade==='steady')return '👍 Steady';
   if(grade==='inaccurate')return '⚠️ Inaccurate';
   if(grade==='blunder')return '🔻 Blunder';
   return 'Recorded';
  }
  if(grade==='top1')return '✨ 最佳';
  if(grade==='good')return '✨ 好手';
  if(grade==='steady')return '👍 稳健';
  if(grade==='inaccurate')return '⚠️ 略缓';
  if(grade==='blunder')return '🔻 失误';
  return '已记录';
 }
 function winrateToneClass(grade:string):string{
  if(grade==='top1'||grade==='good')return 'top1';
  if(grade==='steady'||grade==='unknown')return 'good';
  return 'diverge';
 }
 function toggleSoundAlert(){soundAlert=!soundAlert;try{localStorage.setItem('arknova-sound',soundAlert?'1':'0')}catch{}}
 function onGlobalKey(e:KeyboardEvent){
  const tag=(e.target as HTMLElement|null)?.tagName;
  if(tag==='INPUT'||tag==='TEXTAREA'||tag==='SELECT'||(e.target as HTMLElement|null)?.isContentEditable)return;
  if((e.ctrlKey||e.metaKey)&&e.key.toLowerCase()==='z'&&!e.shiftKey){if(!spectating&&!busy&&!replaying&&live?.undo?.canUndo){e.preventDefault();send({kind:'undo',mode:'step'})}return}
  if(e.ctrlKey||e.metaKey||e.altKey)return;
  if(e.key==='Escape'){detail=null;hintHighlight=null;if(irreversibleReason)answerConfirmation(false);else if(idle){selected='';marketPicks=[]}}
  else if(e.key.toLowerCase()==='h'&&s&&!spectating){e.preventDefault();handOpen=!handOpen}
  else if(e.key.toLowerCase()==='z'&&!spectating&&!busy&&!replaying&&live?.undo?.canUndo){e.preventDefault();send({kind:'undo',mode:'step'})}
  else if(/^[1-5]$/.test(e.key)&&match&&idle&&!busy&&p){const act=p.actions[Number(e.key)-1];if(act){e.preventDefault();chooseRoot(act.kind)}}
 }
 function playerScoreSummary(seat:NonNullable<typeof s>['players'][number]){
  const threshold=seat.conservation<=10?114-2*seat.conservation:124-3*seat.conservation;
  const details=(s?.scoreDetails||[]).filter(d=>d.player===seat.id);
  const endCardCons=details.filter(d=>d.key?.startsWith('final:')||find(d.id)?.kind==='endgame').reduce((sum,d)=>sum+Number(d.conservation||0),0);
  const sponsorCons=details.filter(d=>!(d.key?.startsWith('final:')||find(d.id)?.kind==='endgame')).reduce((sum,d)=>sum+Number(d.conservation||0),0);
  const sponsorApp=details.reduce((sum,d)=>sum+Number(d.appeal||0),0);
  return {threshold,endCardCons,sponsorCons,sponsorApp};
 }
 $: s=view?.state;
 $: cardConditions=s?.cardConditions??s?.cardPlayability;
 $: checkingSetup=!!s&&s.you>=0&&(s.phase==='setup'||s.phase==='actionDraft');$: spectating=!!s&&s.you<0;$: p=s?.players[Math.max(0,s?.you??0)];$: r=s?.resolution;$: pending=s?.pending.find(q=>q.player===s?.you);$: rawExercise=exercises.find(x=>x.id===s?.exercise);$: exercise=rawExercise&&!$aiCoach.exerciseShowHints?{...rawExercise,suggestedCells:undefined,suggestedExtraCells:undefined,suggestedSlots:undefined}:rawExercise;
 $: completedExerciseSet=new Set($aiCoach.completedExercises);
 $: completedExerciseCount=exercises.filter(ex=>completedExerciseSet.has(ex.id)).length;
 $: nextUncompletedExercise=(()=>{if(!exercises.length)return null;const startIdx=Math.max(0,exercises.findIndex(ex=>ex.id===s?.exercise));for(let step=1;step<=exercises.length;step++){const cand=exercises[(startIdx+step)%exercises.length];if(!completedExerciseSet.has(cand.id)&&cand.id!==s?.exercise)return cand}return null})();
 $: if(!match&&s?.phase==='exerciseComplete'&&s.exercise&&!completedExerciseSet.has(s.exercise)){markExerciseCompleted(s.exercise)}
 $: coachTop1=match&&!spectating&&!replaying&&s?.phase==='playing'&&$aiCoach.showAiBadges&&$aiCoach.coachMode!=='winrate'&&$aiCoach.coachMode!=='exam'&&view?.seq!==undefined&&$aiCoach.liveHint?.seq===view.seq?extractCoachTop1($aiCoach.liveHint,s,find):null;
 $: aiTop1ActionKind=coachTop1?.actionKind??null;
 $: aiTop1CardIds=new Set(coachTop1?.cardIds??[]);
 $: if(match&&!spectating&&!replaying&&s?.phase!=='ended'&&$aiCoach.silentPreHint&&live&&$aiCoach.silentPreHint.seq===live.seq&&$aiCoach.silentPreHint.winrate!==null){
  const curSeq=$aiCoach.activeSequence;
  if(!curSeq||(curSeq.steps.length===0&&(curSeq.anchorSeq!==live.seq||curSeq.anchorWinrate===null))){
   const sRoot=extractRootWinrate($aiCoach.silentPreHint.hint);
   startActiveSequence(live.seq,$aiCoach.silentPreHint.winrate,sRoot.expectedRank,sRoot.headSource);
  }
 }
 $: pyRepeatActionBlocked=(()=>{if(live?.engine!=='python'||r?.input?.kind!=='repeatAction')return false;const opts=live?.pyLegalOptions;if(!Array.isArray(opts)||!opts.length)return false;return !opts.some(o=>Array.isArray(o?.key)&&(o.key[0]==='act'||o.key[0]==='repeat'))})();
 $: isSponsorBuildingFallback=live?.engine==='python'&&r?.input?.kind==='freeBuilding'&&Array.isArray(r?.input?.cards)&&r.input.cards.length===1&&String(r.input.cards[0]||'').startsWith('sponsor_');
 $: if(s?.phase&&s.phase!==controlsPhase){controlsPhase=s.phase;controlsExpanded=s.phase==='actionDraft'||s.phase==='ended'}
 $: currentMap=maps.find(m=>m.id===p?.mapId);
 $: zooPlayer=s?.players.find(seat=>seat.id===viewedSeat)||p;
 $: ownZoo=zooPlayer?.id===s?.you;
 $: zooMap=maps.find(m=>m.id===zooPlayer?.mapId);
 $: zooBoard=ownZoo?s?.board||[]:(zooMap?.cells||[]).map(c=>({q:c.q,r:c.r,terrain:c.terrain,restricted:c.requiresBuildII,bonus:c.placementBonusId||'',area:c.continentArea||''}));
 function viewZoo(id:number){viewedSeat=id;buildHover=null;closeCardHover()}
 function cycleZoo(step:number){if(s&&zooPlayer)viewZoo(s.players[(s.players.findIndex(seat=>seat.id===zooPlayer.id)+step+s.players.length)%s.players.length].id)}

 $: displaySlots=[...(s?.display||[]),...Array<string>(6).fill('')].slice(0,6);
 $: displayCards=s||library?displaySlots.map(id=>id?find(id):null):Array<ReferenceCard|null>(6).fill(null);
 $: publishedProjects=(s?.projects||[]).filter(q=>q.row==='published'||find(q.id)?.kind==='project').flatMap(q=>{const card=find(q.id);return card?[{card,occupied:q.occupied}]:[]});
 $: pendingReason=r?.input?.kind==='reconstruction'?'重建 · 选择并搬迁至多3栋建筑':r?.input?.kind==='marineSponsorThree'?'赞助商3 · 选择弃牌收益，或'+(r.sponsorWindow==='before'?'保留至行动后':'跳过'):pending?.reason;
 $: simultaneousChoice=!!s&&s.pending.length>1;
 $: waitingNames=(s?.pending||[]).map(q=>s?.players[q.player]?.name||`第 ${q.player+1} 席`);
 $: simultaneousStatus=(s&&['keep','discard','objective'].includes(s.pending[0]?.kind||''))?s.players.map(seat=>({id:seat.id,name:seat.name,waiting:s!.pending.some(q=>q.player===seat.id)})):[];
 $: hand=s||library?(p?.hand||[]).map(find).filter((x):x is ReferenceCard=>!!x):[];
 $: effects=r?.groups?.[0]||[];
 $: peaceful=!!s&&(!!s.options?.peaceful||s.players.length===1);
 let modifierCard='';let animalExtraPayment=false;let animalWaiverRequirement='';let animalWaiver=false;let partnerChoice='africa';let buildShapes:Record<string,Hex[]>={};let buildSize=2;let buildRotation=0;let buildFlip=false;let buildAnchor:Hex|null=null;let buildHover:Hex|null=null;let buildingKind='enclosure';let university='science';let extraBoost=0;let camouflageSource='';let ignoredRequirement='';let continentTarget='';let spendCardTokens:string[]=[];let repeatBoost=0;let repeatMoney=true;let useBonus='';let cells:Hex[]=[];let project='110';let tier=2;let discardBoost='';
 const cubes:Record<string,string>={income_sawing_1:'削减1个空标准饲养区（以后每次休息再领）',adaptation_3:'适应3：抽3张终局计分卡牌，再弃3张',income_take_card_and_unlock_discard_boost:'收入拿牌，并永久解锁弃牌增强',snap:'精选 1 张展示区卡牌（以后每次休息再领）',free_standard_2:'免费 2 格饲养区（以后每次休息再领）',income_money_5:'收入 5 钱币（立即及以后每次休息）',income_conservation_1:'收入 1 保护点数（立即及以后每次休息）',worker_1:'解锁 1 名协会事务员',money_12:'立即获得 12 钱币',x_3:'立即获得 3 X',reputation_2:'立即获得 2 声望',income_marketing:'营销：按等级付钱打1张赞助商（以后每次休息再领）',conservation_1:'立即获得 1 保护点数',determination_1:'立即执行 1 次果断额外行动',university_1:'立即领取 1 所可用大学',free_special_enclosure:'免费建造 1 座爬行馆或鸟禽馆',income_clever_2:'机灵 2：移动最多 2 张行动卡（以后每次休息再领）',income_pouch_2:'压牌 2：可垫入最多 2 张手牌（以后每次休息再领）',partner_zoo_1:'立即领取 1 个可用合作动物园',remove_continent_marker:'可移除 1 个合格洲区标记并领奖',reputation_3:'立即获得 3 声望',upgrade_action_1:'立即升级 1 张行动卡',animal_magnet:'立即拿取展示区全部动物牌',income_free_person_sponsor:'免费打出 1 张人物赞助商（以后每次休息再领）'};
 function beginCurrentAction(){if(busy||replaying||r||pending||!s||s.awaitingConfirmation||s.phase==='exerciseComplete')return;if(exerciseSnapIdle&&!exerciseSnapReady){error=`请先从展示区选择 ${exerciseSnapLimit===2?'1–2':'1'} 张要捕捉的卡牌`;return}send({kind:'action',confirmTurn,action:exercise?.action||'animals',discardBoost,mode:exercise?.mode,slots:exerciseSnapSlots})}
 function selectingKind(){if(pending?.kind==='animalNext'||r?.input?.kind==='wazaSmallAnimal')return 'animal';if(pending?.kind==='sponsorNext'||['marketing','tokenSponsor'].includes(r?.input?.kind||''))return 'sponsor';return ''}
 function cardStatus(id:string,_state=s){const cp=_state?.cardPlayability?.[id],cc=_state?.cardConditions?.[id];if(cp&&cc){const combine=_state?.pending?.length?cc.context===cp.context:true;return combine?{playable:cp.playable&&cc.playable,reasons:[...new Set([...cp.reasons,...cc.reasons])],context:cp.context||cc.context}:cp}return cp??cc}
 function pickCard(id:string){if(blockedForCardPlay(id))return;viewedSeat=null;if(diggingActive){digCard('hand',id);return}if(r?.input?.kind==='marineSponsorThree'){selectSponsorDiscard(id);return}if(r?.input?.kind==='marineSponsorFour'){chooseSponsorFour(id);return}if(match&&idle){if(cardStatus(id,s)?.playable!==true){detail=find(id)||null;return}const card=find(id);if(card?.kind==='animal'||card?.kind==='sponsor'){chooseRoot(card.kind==='animal'?'animals':'sponsors');send({kind:'action',action:rootAction,boost,discardBoost,confirmTurn}).then(sent=>{if(sent&&p?.hand.includes(id))selected=id});return}}if(selectableCards.has(id)){selectCard(id)}else{detail=find(id)||null}}
 function cardOptions(kind:string,_state=s,_resolution=r,_busy=busy){const hasCond=!!(_state?.cardPlayability||_state?.cardConditions);return [...hand.filter(c=>c.kind===kind).map(card=>({card,caption:'手牌',disabled:false})),...(r?.upgraded?s?.display.map((id,i)=>{const card=find(id),baseCost=card?.liveValues?.cost?.current??Number((card?.facts as any)?.cost??0);return {card,caption:kind==='animal'?'公共 '+(i+1)+'槽 · +'+(i+1)+'钱（共 '+(baseCost+i+1)+' 钱）':'公共 '+(i+1)+'槽 · +'+(i+1)+'钱',disabled:!inReputationRange(i)}}).filter((x):x is {card:ReferenceCard;caption:string;disabled:boolean}=>!!x.card&&x.card.kind===kind)||[]:[])].filter(x=>{if(x.disabled)return false;const st=cardStatus(x.card.id,_state);return hasCond?st?.playable===true:st?.playable!==false}).map(x=>({...x,disabled:_busy}))}
 function blockedForCardPlay(id:string){return !replaying&&!!selectableKind&&cardStatus(id,s)?.playable===false}
 function handUnavailable(card:ReferenceCard){return !replaying&&!!selectableKind&&(blockedForCardPlay(card.id)||card.kind!==selectableKind)}
 $: buildingAvailable=(kind:string,size:number,extra=false)=>s?.availableBuilds===undefined||s.availableBuilds.some(option=>option.kind===kind&&option.size===size&&!!option.extra===extra);
 $: projectAvailable=(id:string)=>s?.associationProjectOptions===undefined||(s.associationProjectOptions[id]?.length||0)>0;
 function selectBuilding(kind:string,size=1){viewedSeat=null;buildingKind=kind;buildSize=size;buildAnchor=null;buildHover=null;cells=[]}
 $: associationControls={r,p,pending,busy,replaying,state:s,extra:associationExtraWorkers};
 $: associationUnavailable=(kind:string,target='')=>{const {r,p,pending,busy,replaying,state,extra}=associationControls;if(busy||replaying)return true;if(r?.input?.kind==='free_university'||r?.input?.kind==='free_partner')return kind!==r.input.kind.slice(5)||!r.input.cards?.includes(target);if(pending?.kind!=='associationNext')return true;if(kind==='donate')return !r?.upgraded||!r?.played||(p?.donationCost??-1)<0||(p?.money??0)<(p?.donationCost??0);if(kind==='partner'&&!state?.partnerOptions?.includes(target))return true;if(kind==='university'&&!state?.universityOptions?.includes(target))return true;if(kind==='hire'&&(r?.variant!==2||r.upgraded||(p?.workers||0)>=4))return true;const task=kind==='hire'?'project':kind,normal=task==='project'&&p?.played.includes('203')?4:({reputation:2,partner:3,university:4,project:5} as Record<string,number>)[task]||5,additional=r?.variant===2&&r.upgraded?extra:0,cost=Math.max(0,normal-2*additional),placed=p?.associationWorkers?.[task]??(p?.used[task]?2*p.used[task]-1:0);return !r||placed>=2||cost<0||(p?.available||0)<(placed>=1?2:1)+additional||r.remaining<cost||!!r.tasks?.includes(task)};

 function doAssociationTask(kind:string,target=''){if(associationUnavailable(kind,target))return;if(r?.input?.kind==='free_university'||r?.input?.kind==='free_partner'){send({kind:'choice',choice:target});return}if(kind==='donate')send({kind:'choice',choice:'donate'});else send({kind:'choice',tasks:[{kind,target,...(r?.variant===2&&r.upgraded?{extraWorkers:associationExtraWorkers}:{})}]})}
 function isBaseProject(id:string){return !!s?.projects.some(q=>q.id===id&&q.row==='base'&&find(id)?.kind==='baseProject')}
 function supportProject(id:string,tier:number){if(associationUnavailable('project'))return;const releasing=(find(id)?.facts as any)?.mechanism==='release';if(releasing&&(!releaseCandidates.some(c=>c.id===releaseAnimal)||!releaseSource.ready)){error='请选择要放归的动物，并完成住房来源选择。';return}send({kind:'choice',...(releasing?sourceCommand(releaseSource):{}),tasks:[{kind:'project',target:id,tier,animal:releaseAnimal,...(r?.variant===2&&r.upgraded?{extraWorkers:associationExtraWorkers}:{})}],...(isBaseProject(id)&&useBonus==='base_project_requirement_icon_1'&&heldBonusIds.includes(useBonus)?{useBonus}:{}),...(isBaseProject(id)&&spendCardTokens.length?{spendCardTokens}:{})});useBonus='';spendCardTokens=[]}
 $: taskUnavailable=(kind:string,cost:number)=>{const {r,p,extra}=associationControls,placed=p?.associationWorkers?.[kind]??(p?.used[kind]?2*p.used[kind]-1:0),additional=r?.variant===2&&r.upgraded?extra:0,required=Math.max(0,cost-2*additional);return !r||placed>=2||(p?.available||0)<(placed>=1?2:1)+additional||r.remaining<required||!!r.tasks?.includes(kind)};
 $: selectableKind=pending?.kind==='animalNext'||r?.input?.kind==='wazaSmallAnimal'?'animal':pending?.kind==='sponsorNext'||['marketing','tokenSponsor'].includes(r?.input?.kind||'')?'sponsor':'';
 $: handInputActive=!!pending&&!busy&&!replaying&&['animalPouch','mapPouch','harborAfter','sun_bathing','glide','storeCard'].includes(r?.input?.kind||'');
 const referencedCards=(ids:string[])=>ids.map(find).filter((card):card is ReferenceCard=>!!card);
 $: idleHandCards=new Set(match&&idle?hand.filter(c=>(c.kind==='animal'||c.kind==='sponsor')&&cardStatus(c.id,s)?.playable===true).map(c=>c.id):[]);
 $: selectableCards=new Set<string>(spectating?[]:diggingActive?hand.map(c=>c.id):r?.input?.kind==='marineSponsorThree'&&!busy&&!replaying?hand.filter(c=>r.upgraded||c.kind==='sponsor').map(c=>c.id):r?.input?.kind==='marineSponsorFour'&&!busy&&!replaying?[...hand.filter(c=>r.upgraded||c.kind==='sponsor').map(c=>c.id),...(!r.upgraded?s?.display.filter(id=>find(id)?.kind==='sponsor')||[]:[])]:library&&!busy&&!replaying&&pending?[...(p?.hand.filter(id=>find(id)?.kind===selectableKind)||[]),...(r?.upgraded&&['animalNext','sponsorNext'].includes(pending.kind)?s?.display.filter((id,i)=>find(id)?.kind===selectableKind&&[0,2,4,7,10,13][i]<=(p?.reputation||0))||[]:[])]:[]);


 $: takingPublic=!busy&&!replaying&&!!pending&&(pending.kind==='reputationDraw'||(diggingActive||r?.input?.kind==='cardsMode'&&r.power>=(r.upgraded?3:5)||['snap','takeInRange','cardsDraw'].includes(r?.input?.kind||'')||r?.input?.kind==='marineSponsorFour'&&!r.upgraded));
 $: publicTakeOptions=(s?.display||[]).map((id,i)=>({card:find(id),caption:'公共 '+(i+1)+' 槽',disabled:busy||(diggingActive?false:r?.input?.kind==='cardsMode'?r.power<(r.upgraded?3:5):r?.input?.kind==='marineSponsorFour'?find(id)?.kind!=='sponsor':pending?.kind==='reputationDraw'?i>=pending.count:r?.input?.kind!=='snap'&&[0,2,4,7,10,13][i]>(p?.reputation||0))})).filter((x):x is {card:ReferenceCard;caption:string;disabled:boolean}=>!!x.card);
 $: takeableCards=new Set(takingPublic?publicTakeOptions.filter(x=>!x.disabled).map(x=>x.card.id):[]);
 $: publicEffectActive=!!pending&&!busy&&!replaying&&['mark','sharkAttack'].includes(r?.input?.kind||'');
 $: publicEffectOptions=(s?.display||[]).flatMap((id,i)=>{const card=find(id);return card&&card.kind==='animal'&&(r?.input?.kind==='mark'?s?.displayMarks?.[id]===undefined:r?.input?.kind==='sharkAttack'&&r.input.cards?.includes(id))?[{card,caption:'公共 '+(i+1)+'槽',disabled:!publicEffectActive}]:[]});
 $: publicEffectCards=new Set(publicEffectActive?publicEffectOptions.map(o=>o.card.id):[]);
 function pickPublicEffect(id:string){if(!publicEffectCards.has(id))return;if(r?.input?.kind==='sharkAttack')toggleTarget(id);else selectCard(id)}
 function takePublic(id:string){if(diggingActive){digCard('display',id);return}if(r?.input?.kind==='cardsMode'){if(takeableCards.has(id))send({kind:'choice',mode:'snap',slots:[s!.display.indexOf(id)]});return}if(r?.input?.kind==='marineSponsorFour'){if(takeableCards.has(id))selectCard(id);return}if(takeableCards.has(id))send({kind:'choice',slots:[s!.display.indexOf(id)]})}

 $: actionEntityContext={s,r,p,pending,busy,replaying,exercise,extraBoost,discardBoost,exerciseSnapSlots,exerciseSnapReady};
 $: actionEntityIntent=(kind:string):{label:string;command:Record<string,unknown>}|null=>{const {s,r,p,pending,busy,replaying,exercise,extraBoost,discardBoost,exerciseSnapSlots,exerciseSnapReady}=actionEntityContext;if(!s||!p||busy||replaying)return null;const a=p.actions.find(a=>a.kind===kind);if(!a)return null;
 if(r?.input?.kind==='extraAction'){if(r.input.cards?.some(k=>k.startsWith('only:'))&&!r.input.cards.includes('only:'+kind))return null;return {label:'行动卡 · 追加'+label(kind),command:{kind:'choice',action:kind,boost:Number(extraBoost),discardBoost}}}
 if(pending?.kind==='upgrade'||pending?.kind==='milestone')return a.upgraded?null:{label:'行动卡 · 升级'+label(kind),command:{kind:'choice',choice:'upgrade',target:kind}};
 if(r?.input?.kind==='clever')return {label:'行动卡 · 机灵移动'+label(kind),command:{kind:'choice',target:kind}};
 if(r?.input?.kind==='marineCleverMove'||r?.input?.kind==='marineClever'&&!r.input.count)return {label:'行动卡 · 机灵移动'+label(kind),command:{kind:'choice',choice:'move',target:kind}};
 if(r?.input?.kind==='attachMultiplier')return {label:'行动卡 · 放置双重到'+label(kind),command:{kind:'choice',target:kind}};
 if(!r&&!pending&&!s.pending.length&&!s.awaitingConfirmation&&s.phase==='playing'&&s.active===s.you&&(match||(kind===(exercise?.action||'animals')&&exerciseSnapReady)))return {label:'行动卡 · 开始'+label(kind)+'行动',command:{kind:'action',confirmTurn,action:kind,discardBoost,mode:exercise?.mode,slots:exerciseSnapSlots}};
 return null;};
 function pressActionEntity(kind:string){if(match&&idle){chooseRoot(kind);return}const intent=actionEntityIntent(kind);if(intent)send(intent.command)}
 function inReputationRange(i:number){return [0,2,4,7,10,13][i]<=(p?.reputation??0)}
 $: animalSelecting=pending?.kind==='animalNext'||r?.input?.kind==='wazaSmallAnimal';
 $: heldBonusIds=[...new Set(p?.bonusTiles||[])].filter(id=>['marketing','extra_shift_1','ignore_animal_requirements_3','base_project_requirement_icon_1'].includes(id)&&!p?.usedBonusTiles?.includes(id));
 $: bonusTurnAvailable=r?.action!=='venom_repair'&&!!s&&!!p&&!busy&&!replaying&&s.phase==='playing'&&s.active===s.you&&!s.inBreak&&s.pending.every(q=>q.player===s!.you);
 $: baseProjectBonusAvailable=bonusTurnAvailable&&pending?.kind==='associationNext'&&r?.player===s?.you&&!associationUnavailable('project')&&!!s?.projects.some(q=>q.row==='base'&&(s?.associationProjectOptions?.[q.id]?.length||0)>0);
 $: heldBonusTiles=heldBonusIds.filter(id=>id!=='base_project_requirement_icon_1'||baseProjectBonusAvailable).map(id=>({id,disabled:!bonusTurnAvailable||(id==='ignore_animal_requirements_3'?(!animalSelecting||r?.player!==s?.you):id==='base_project_requirement_icon_1'?pending?.kind!=='associationNext'||r?.player!==s?.you:false)}));
 $: if(useBonus&&!heldBonusTiles.some(tile=>tile.id===useBonus&&!tile.disabled))useBonus='';
 function chooseHeldBonus(id:string){if(!heldBonusTiles.some(tile=>tile.id===id&&!tile.disabled))return;if(id==='marketing'||id==='extra_shift_1'){useBonus='';send({kind:'useBonus',choice:id});return}useBonus=useBonus===id?'':id}
 $: housingAnimal=library&&p?find(selected):undefined;
 $: accommodation=housingFacts(housingAnimal);
 $: housingCandidates=animalSelecting&&p&&s&&housingAnimal?eligibleHousing(p,s.board,housingAnimal,currentMap):[];
 $: if(animalSelecting&&!housingCandidates.some(e=>e.id===enclosure))enclosure=housingCandidates[0]?.id||0;
 $: housingBuilding=housingCandidates.find(e=>e.id===enclosure);
 $: housingSpecial=!!housingBuilding&&housingBuilding.kind!=='enclosure';
 $: housingNeed=accommodation.specialEnclosures?.find(sp=>sp.type===housingFamily(housingBuilding?.kind||''))?.capacity??-1;
 $: housingOptions=housingSpecial&&p&&s&&housingAnimal?capacityOptions(p.enclosures.filter(e=>animalTerrainSatisfied(p,s.board,housingAnimal,e)),housingFamily(housingBuilding!.kind)):[];
 $: nextHousingKey=animalSelecting?selected+':'+enclosure:'';
 $: if(nextHousingKey!==housingKey){if(nextHousingKey.split(':')[0]!==housingKey.split(':')[0])housingMethod='enclosure';housingKey=nextHousingKey;const option=housingOptions.find(o=>o.id===enclosure),n=Math.max(0,Math.min(housingNeed,option?.limit||0));housingAllocation=option&&(n>0||housingNeed===0)?{[enclosure]:n}:{}}
 $: flockAvailable=!!p&&!!housingAnimal&&flockEligible(p,housingAnimal,(p.played||[]).map(find).filter((c):c is ReferenceCard=>!!c));
 $: housingValid=housingMethod==='flock'?flockAvailable:!housingBuilding?false:!housingSpecial?true:housingNeed>=0&&Object.values(housingAllocation).reduce((a,n)=>a+n,0)===housingNeed&&(housingNeed!==0||Object.keys(housingAllocation).length===1)&&Object.entries(housingAllocation).every(([id,n])=>housingOptions.some(o=>o.id===Number(id)&&n<=o.limit)&&(housingNeed===0?n===0:n>0));
 $: migrationDestination=p?.enclosures.find(e=>e.id===(r?.migrationDestination||r?.input?.count));
 $: migrationCandidates=(p?.played||[]).filter(id=>!p?.rescued?.includes(id)&&!r?.migrated?.includes(id)).map(find).filter((c):c is ReferenceCard=>!!c&&c.kind==='animal'&&!!housingFacts(c).specialEnclosures?.some(sp=>sp.type===housingFamily(migrationDestination?.kind||'')));
 $: migratingAnimal=library?find(selected):undefined;
 $: migrationNeed=housingFacts(migratingAnimal).specialEnclosures?.find(sp=>sp.type===housingFamily(migrationDestination?.kind||''))?.capacity??-1;
 $: migrationOptions=p&&s&&migrationDestination&&migratingAnimal?capacityOptions(p.enclosures.filter(e=>animalTerrainSatisfied(p,s.board,migratingAnimal,e)),housingFamily(migrationDestination.kind)).map(o=>({...o,limit:o.limit+(migrationSource.ready?(migrationSource.sourceAllocation?.[o.id]||0):0)})):[];
 $: nextMigrationKey=r?.input?.kind==='migration'?selected+':'+migrationDestination?.id:'';
 $: if(nextMigrationKey!==migrationHousingKey){migrationHousingKey=nextMigrationKey;const option=migrationOptions.find(o=>o.id===migrationDestination?.id),n=Math.max(0,Math.min(migrationNeed,option?.limit||0));migrationAllocation=option&&(n>0||migrationNeed===0)?{[option.id]:n}:{}}
 $: migrationHousingValid=migrationNeed>=0&&!!migrationDestination&&Object.prototype.hasOwnProperty.call(migrationAllocation,migrationDestination.id)&&Object.values(migrationAllocation).reduce((a,n)=>a+n,0)===migrationNeed&&(migrationNeed!==0||Object.keys(migrationAllocation).length===1)&&Object.entries(migrationAllocation).every(([id,n])=>migrationOptions.some(o=>o.id===Number(id)&&n<=o.limit)&&(migrationNeed===0?n===0:n>0));
 $: availableReleaseProjects=library&&p&&s&&pending?.kind==='associationNext'&&!associationUnavailable('project')?[...hand.filter(c=>c.kind==='project'&&projectAvailable(c.id)),...s.projects.map(q=>projectAvailable(q.id)?find(q.id):undefined).filter((c):c is ReferenceCard=>!!c),...(r?.upgraded?s.display.map((id,i)=>{const c=find(id);return c?.kind==='project'&&projectAvailable(id)&&inReputationRange(i)&&p.money>=i+1?c:undefined}).filter((c):c is ReferenceCard=>!!c):[])].filter(c=>(c.facts as any)?.mechanism==='release'):[];
 $: releaseRequiredTags=new Set(availableReleaseProjects.map(c=>String((c.facts as any)?.condition?.tag||'')).filter(Boolean));
 $: releaseCandidates=library&&availableReleaseProjects.length?(p?.played||[]).filter(id=>!p?.rescued?.includes(id)).map(find).filter((c):c is ReferenceCard=>!!c&&c.kind==='animal'&&(releaseRequiredTags.size===0||c.tags.some(t=>releaseRequiredTags.has(t)))):[];
 $: if(releaseAnimal&&!releaseCandidates.some(c=>c.id===releaseAnimal))releaseAnimal='';
 $: playedTargets=new Set(!busy&&!replaying?(r?.input?.kind==='symbiosis'?(r.input.cards||[]).map(key=>key.split(':')[0]):r?.input?.kind==='expedition'?(r.input.cards||[]):(r?.input?.kind==='migration'?migrationCandidates:pending?.kind==='associationNext'?releaseCandidates:[]).map(c=>c.id)):[]);
 function pickPlayed(id:string){if(!playedTargets.has(id)){detail=find(id)||null;return}if(r?.input?.kind==='symbiosis'){const options=(r.input.cards||[]).filter(key=>key.startsWith(id+':'));selected=id;if(options.length===1)send({kind:'choice',choice:options[0]});return}if(r?.input?.kind==='expedition'){send({kind:'choice',choice:'discard',cards:[id]});return}if(r?.input?.kind==='migration')selected=id;else releaseAnimal=id}
 $: enclosureInput=['expandEnclosure','sawing'].includes(r?.input?.kind||'');
 $: enclosureCandidates=enclosureInput?(p?.enclosures||[]).filter(e=>e.kind==='enclosure'&&(r?.input?.kind==='expandEnclosure'?e.cells.length<5:!e.animal)):[];
 $: if(enclosureInput&&!enclosureCandidates.some(e=>e.id===enclosure))enclosure=enclosureCandidates[0]?.id||0;
 $: chosenEnclosure=enclosureCandidates.find(e=>e.id===enclosure);
 function chooseEnclosure(id:number){viewedSeat=null;if(busy||replaying)return;if(r?.input?.kind==='reconstruction'){reconstructionPlanner?.pickBuilding(id);return}if(enclosureInput&&!enclosureCandidates.some(e=>e.id===id))return;if(animalSelecting){if(!housingCandidates.some(e=>e.id===id))return;housingMethod='enclosure'}if(enclosure!==id){enclosure=id;if(enclosureInput){cells=[];buildHover=null}}}
 function pickHex(h:Hex){if(busy||replaying)return;if(r?.input?.kind==='reconstruction'){reconstructionPlanner?.pickAnchor(h);return}if(placement){buildAnchor={q:h.q,r:h.r};return}const limit=pending?.kind==='sponsorNext'?5:pending?.kind==='buildNext'?Math.min(5,r?.remaining||1):['expandEnclosure','posturing'].includes(r?.input?.kind||'')?1:['engineerCopy','freeBuilding','marketing','tokenSponsor','marineSponsorFour'].includes(r?.input?.kind||'')?((find(selected)?.facts as any)?.uniqueBuilding?.cells?.length||5):2;cells=cells.some(c=>c.q===h.q&&c.r===h.r)?cells.filter(c=>c.q!==h.q||c.r!==h.r):[...cells.slice(-(limit-1)||cells.length),{q:h.q,r:h.r}];}
 function buildingCells(anchor:Hex|null,shape:Hex[],rotation:number,flip:boolean):Hex[]{return anchor?shape.map(h=>{let {q,r}=h;if(flip)[q,r]=[r,q];for(let i=0;i<rotation;i++)[q,r]=[-r,q+r];return {q:q+anchor.q,r:r+anchor.r}}):[]}
 $: buildSelection=resolveBuildSelection(buildingKind,buildSize,buildShapes,pending?.kind==='buildNext'?s?.availableBuilds:undefined);
 $: selectedBuildKind=buildSelection?.kind||buildingKind;
 $: selectedBuildSize=buildSelection?.size||0;
 $: currentBuildShape=buildSelection?.cells||[];
 $: selectedBuildAvailable=!!buildSelection&&(buildingAvailable(selectedBuildKind,currentBuildShape.length)||buildingAvailable(selectedBuildKind,currentBuildShape.length,true));

 function bonusShape(target:string,shapes:Record<string,Hex[]>){const [kind,n]=target.split(':');const standard=kind.startsWith('standard_');return {kind:standard?'enclosure':kind,cells:shapes[standard?'enclosure:'+kind.slice(9):kind==='enclosure'?'enclosure:'+n:kind]||[]}}
 $: buildTargets=(r?.input?.cards||[]).map(target=>({target,...bonusShape(target,buildShapes)}));
 $: bonusTarget=buildTargets.find(t=>t.target===bonusBuildTarget)||buildTargets[0];
 $: sponsorBuilding=(pending?.kind==='sponsorNext'||['marketing','tokenSponsor'].includes(r?.input?.kind||'')||r?.input?.kind==='marineSponsorFour'&&r.upgraded)?(find(selected)?.facts as any)?.uniqueBuilding:null;
 $: placement=pending?.kind==='buildNext'?{key:'build:'+selectedBuildKind+':'+selectedBuildSize,kind:selectedBuildKind,cells:currentBuildShape,allowFlip:true,caption:label(selectedBuildKind)+' · '+currentBuildShape.length+'格'}:
 sponsorBuilding?.present?{key:'sponsor:'+selected,kind:'sponsor',cells:(sponsorBuilding.cells||[]).map(([q,r]:number[])=>({q:q-sponsorBuilding.cells[0][0],r:r-sponsorBuilding.cells[0][1]})),allowFlip:!!(sponsorBuilding.placement||sponsorBuilding).reflectionAllowed,caption:'独有建筑 · '+sponsorBuilding.cells.length+'格'}:
 ['engineerCopy','freeBuilding'].includes(r?.input?.kind||'')&&bonusTarget?{key:r?.input?.kind+':'+bonusTarget.target,...bonusTarget,allowFlip:!isSponsorBuildingFallback,caption:(isSponsorBuildingFallback?'独有建筑':label(bonusTarget.kind))+' · '+bonusTarget.cells.length+'格'}:
 r?.input?.kind==='freeBuild2'?{key:'free2',kind:'enclosure',cells:buildShapes['enclosure:2']||[],allowFlip:true,caption:'免费2格饲养区'}:
 r?.input?.kind==='posturing'?{key:'posturing:'+freeSmallKind,kind:freeSmallKind,cells:[{q:0,r:0}],allowFlip:false,caption:'免费'+label(freeSmallKind)}:null;
 $: if((placement?.key||'')!==placementKey){placementKey=placement?.key||'';buildAnchor=null;buildHover=null;buildRotation=0;buildFlip=false;cells=[]}
 $: hoveredCardObj=hoveredCardId&&library&&p?find(hoveredCardId):undefined;
 $: hoverEligibleEnclosures=ownZoo&&!replaying&&hoveredCardObj?.kind==='animal'&&s&&p?eligibleHousing(p,s.board,hoveredCardObj,zooMap).map(e=>e.id):[];
 $: if(buildAnchor&&placement)cells=buildingCells(buildAnchor,placement.cells,buildRotation,placement.allowFlip&&buildFlip);
 $: buildHoverCells=busy||replaying?[]:r?.input?.kind==='expandEnclosure'&&chosenEnclosure&&buildHover?[...chosenEnclosure.cells,buildHover]:placement?buildingCells(buildHover,placement.cells,buildRotation,placement.allowFlip&&buildFlip):[];
 $: mapPlacementCells=r?.input?.kind==='expandEnclosure'&&chosenEnclosure&&cells.length?[...chosenEnclosure.cells,...cells]:cells;
 const opLabels:Record<string,string>={place_multiplier:'给任意行动卡放置双重',marine_hunter:'动物2 · 检查无动物手牌后狩猎',constriction:'缠绕 · 按两条轨的当前领先放置',marine_clever:'卡牌4 · 行动后机灵',university_search:'动物类大学 · 选择是否搜牌',pilfering_1:'偷窃1 · 魅力领先者',pilfering_2:'偷窃2 · 两条轨道分别执行',pilfer_rank:'偷窃 · 判断当前领先者',inventive:'创造力 · 获得 X',pouch:'育儿袋 · 垫手牌换魅力',jumping:'跳跃 · 钱币与休息',perception_4:'洞察力 · 抽4留2',full_throated:'洪亮 · 解锁协会事务员',posturing:'姿态 · 免费建亭',assertion:'执着 · 选择未入局项目',dominance:'支配 · 灵长类项目',determination:'果断 · 追加任意行动',action_association:'追加协会行动',action_building:'追加建造行动',action_cards:'追加卡牌行动',action_sponsors:'追加赞助商行动',camouflage:'伪装 · 本回合一次忽略条件',symbiosis:'共生 · 复制另一海洋动物的能力',scavenging:'食腐 · 随机查看弃牌并保留1张',peacocking:'炫耀 · 免费建造',glide:'滑翔 · 弃手牌换图标奖励',glide_reward:'滑翔 · 选择一份图标奖励',scuba_dive:'蛙潜 · 公开翻牌并找赞助商',marketing:'营销 · 按等级付钱打赞助商',monkey_gang:'猴子帮 · 找首张灵长图标牌',continent_marker:'洲区 · 移除标记并领取奖励',rescue_digging:'救助站 · 刨挖并决定是否救护',archeologist:'考古学家 · 选择一个未覆盖奖励',repeat_map_bonus:'发掘场 · 连续领取同一覆盖奖励',appeal_income:'按当前魅力领取收入',kiosk_income:'领取贩售亭收入',map_income:'领取地图收入',take_in_range:'从牌库或声望范围取牌',free_build_choice:'免费建造亭子',multiplier_association:'给协会卡放置双重',multiplier_building:'给建造卡放置双重',multiplier_card:'给卡牌行动放置双重',multiplier_sponsors:'给赞助商卡放置双重',shark_attack:'鲨鱼袭击 · 展示区动物',mark:'标记 · 行动完成后选择展示区动物',trade:'珊瑚交换 · X与钱币',digging:'刨挖 · 换手牌或刷新展示区卡牌',reef_money:'珊瑚效果 · 钱币',take_card_in_range:'珊瑚效果 · 声望范围取牌',extra_shift:'加班 · 收回协会事务员',cut_down:'削减 · 移除空饲养区',animal_magnet:'动物吸引 · 取走全部展示区动物',sea_animal_magnet:'海洋魅力 · 取走带海洋图标的展示区卡牌',map_wave:'冲浪 · 弃最低位并补列',sawing:'削减空标准饲养区',region_income:'完整分区收入',store_card:'储藏1张手牌',return_worker:'加班 · 收回协会事务员',unlock_discard_boost:'永久解锁弃牌增强',upgrade_action:'升级行动卡',gain:'印刷收益',sprint:'疾跑 · 从牌库抽牌',pack:'群居 · 统计园内食肉图标',hunter:'狩猎 · 翻牌并选动物',clever:'机灵 · 行动卡移至 1',boost_sponsors:'推动赞助商',boost_association:'推动协会',boost_animal:'推动动物',boost_card:'推动卡牌',boost_building:'推动建造',appeal:'珊瑚效果 · 魅力',reputation:'珊瑚效果 · 声望',conservation_point:'珊瑚效果 · 保护点数',sun_bathing:'日光浴 · 出售手牌',resistance:'抵抗 · 额外终局计分卡牌',iconic_animal:'标志性动物',sponsor_magnet:'招商',snapping_1:'捕捉 1',snapping_2:'捕捉 2',adapt:'适应'};
 function find(id:string){const all=library?.cards||[];const card=(s?.ruleset==='marine'?all.find(c=>c.id===id&&c.set==='marine'):undefined)||all.find(c=>c.id===id&&(c.set==='base'||c.set==='promo'));const displayed=card&&peaceful?peacefulCard(card):card;return displayed&&s?.cardValues?.[id]?{...displayed,liveValues:s.cardValues[id]}:displayed}
 function effectSourceLabel(src:string){const c=find(src);if(c)return `${src} · ${cardNameL(c,$locale)}`;const fixedZh:Record<string,string>={map:'地图',reef:'珊瑚',marine_reef_order:'同时效果',token:'休息收入',hand:'大学（手牌上限+声望）',science_rep:'大学（科研+声望）'};const fixedEn:Record<string,string>={map:'Map',reef:'Reef',marine_reef_order:'Simultaneous Effects',token:'Break Income',hand:'University (Hand Limit + Rep)',science_rep:'University (Science + Rep)'};const fixed=$locale==='en'?fixedEn:fixedZh;if(fixed[src])return fixed[src];const mMap=/^map(\w+)$/.exec(src);if(mMap)return `${t($locale,'地图','Map')} ${mMap[1]}`;const mAct=/^(animals|build|cards|association|sponsors)_(\d+)$/.exec(src);if(mAct)return `${labelL(mAct[1],$locale)} ${mAct[2]}`;return labelL(src,$locale)}
 function effectText(e:RuntimeEffect){const raw=(()=>{if(e.op==='water_affinity')return '亲水 · 萌宠园邻水时 +'+e.amount+'魅力';if(e.sponsor?.op==='find_person_sponsor')return '搜寻人物赞助商';if(e.op==='project_search')return '项目奖励 · 搜寻首张'+label(e.tag||'')+'图标牌';if(e.op==='hypnosis_execute')return '催眠 · 选择已锁定对手的行动卡';if(e.sponsor?.op==='optional_relocate_buildings')return '重建 · 搬迁至多3栋建筑';if(e.sponsor){const f=e.sponsor;if(f.op==='gain')return typeof f.count==='number'?`${label(f.resource||'')} +${f.count}`:`按当前条件计算${label(f.resource||'')}`;return ({optional_choose_one:'远征 · 弃人物或蛙潜3',optional_expand_standard_enclosure:'免费扩大一个标准饲养区',choose_and_store:'选择小型或大型并检索',optional_spend_token_and_play_sponsor:'花1枚标记，按等级付钱打赞助商',optional_donate:'按科研折扣捐赠一次',search_discard:'从弃牌堆找回萌宠',paired_gains:'领取保护点数，并给其他玩家对应钱币',choose_card_source:'从牌库或声望范围取牌',optional_build:'免费建造',optional_tuck_from_hand:'压手牌换魅力',optional_move_action_card:'行动完成后移动行动卡',hire_association_worker:'解锁1名协会事务员',mark_display_animal:'标记展示区动物',hunter:'狩猎',draw_keep_discard:'抽2张，保留1张',optional_sell_hand_cards:'出售手牌',gain_resources:'领取新类型图标奖励'} as Record<string,string>)[f.op]||'结算赞助商效果'}if(e.op==='group')return '领取项目奖励';if(e.op==='project_cube')return '移走地图方块，领取其奖励';return e.op==='gain'?`${label(e.resource||'')} +${e.amount}`:`${abilityNames[e.op]||opLabels[e.op]||e.op}${e.amount?' '+e.amount:''}`})();return trServer(raw,$locale)}
 function chooseCard(id:string){if(blockedForCardPlay(id))return;if(busy||replaying){detail=find(id)||null;return}if(['animalPouch','mapPouch','sun_bathing','glide','adapt'].includes(r?.input?.kind||'')){toggleTarget(id);return}if(r?.input?.kind==='marineSponsorThree'){selectSponsorDiscard(id);return}if(r?.input?.kind==='marineSponsorFour'){chooseSponsorFour(id);return}if(['keep','discard'].includes(pending?.kind||'')){toggleTarget(id);return}if(idleHandCards.has(id)){pickCard(id);return}if(!selectableKind&&!handInputActive){detail=find(id)||null;return}selectCard(id);}
 function toggleTarget(id:string){if(busy||replaying)return;if(picks.includes(id)){picks=picks.filter(x=>x!==id);return}const limit=pending?.kind==='keep'||pending?.kind==='discard'?pending.count:r?.input?.count||1;if(limit>0)picks=[...picks,id].slice(-limit);}
 async function api(path:string,body?:unknown){const response=await fetch(path,{method:body===undefined?'GET':'POST',headers:{'Content-Type':'application/json',...(token?{Authorization:`Bearer ${token}`}:{})},...(body===undefined?{}:{body:JSON.stringify(body)})});const data=await response.json();if(!response.ok)throw Object.assign(Error(data.error||'请求失败'),{status:response.status});return data}
 let transferLink='';let transferCopyStatus='';let transferExpires='';let incomingTransfer='';let incomingRoom='';let deviceRevoked=false;
 async function createTransfer(){if(!live||busy)return;busy=true;error='';transferCopyStatus='';try{const linkReady=api(`/api/rooms/${live.code}/device-transfer`,{}).then(d=>{const u=new URL('/play',location.origin);u.searchParams.set('room',live!.code);u.hash=new URLSearchParams({transfer:d.ticket}).toString();transferLink=u.toString();transferExpires=new Date(d.expiresAt).toLocaleTimeString();return transferLink});
 // Start clipboard access in the tap gesture; Safari accepts the text as a promise.
 const copied=typeof ClipboardItem!=='undefined'&&navigator.clipboard?.write?navigator.clipboard.write([new ClipboardItem({'text/plain':linkReady.then(link=>new Blob([link],{type:'text/plain'}))})]).then(()=>true,()=>false):Promise.resolve(false);
 await linkReady;if(await copied){transferCopyStatus='已复制到剪贴板，可直接发送给自己'}else{await copyTransfer()}
 }catch(e){error=String(e)}finally{busy=false}}
 async function cancelTransfer(){if(!live||busy)return;busy=true;try{await api(`/api/rooms/${live.code}/device-transfer/cancel`,{});transferLink=''}catch(e){error=String(e)}finally{busy=false}}
 async function copyTransfer(){try{await navigator.clipboard.writeText(transferLink);transferCopyStatus='已复制到剪贴板，可直接发送给自己'}catch{transferCopyStatus='浏览器未允许自动复制，请点击“复制链接”重试或长按下方链接复制。'}}
 async function claimTransfer(){if(busy||!incomingTransfer)return;busy=true;error='';try{const d=await api(`/api/rooms/${incomingRoom}/device-transfer/claim`,{ticket:incomingTransfer});incomingTransfer='';const u=new URL(location.href);u.hash='';history.replaceState(history.state,'',u);acceptRoom(d)}catch(e){error=String(e)}finally{busy=false}}
 async function checkDeviceIdentity(){if(!match||!live||!token||deviceRevoked)return;try{await api(`/api/rooms/${live.code}`)}catch(e){if((e as any).status===401||(e as any).status===403){deviceRevoked=true;transferLink='';clearTimeout(reconnect);if(socket){socket.onclose=null;socket.close()}error='此设备身份已失效，可能已转移到其他设备。请在新设备继续操作。'}}}
 async function reclaimControl(){if(!live||busy)return;busy=true;error='';try{accept(await api(`/api/rooms/${live.code}/reclaim`,{}))}catch(e){error=String(e)}finally{busy=false}}
 let forceUndoConfirm:{mode:'force-step'|'force-to';targetSeq:number;targetTurn:number;stepsReverted:number;includesOthers:boolean;requiresConsent:boolean;isReplayTarget:boolean}|null=null;
 let dismissedForceUndoNoticeId='';
 let lastHandledForceUndoNoticeId='';
 let lastExamSyncKey='';
 $: if(match&&live?.started&&live.you>=0&&live.forceUndoUsed){markExamCompromised(live.code,live.you,'本局使用过强制撤回')}
 $: if(match&&live?.started&&live.you>=0&&token&&!deviceRevoked&&backendMeta?.features?.forceUndo){
  const wantExam=$aiCoach.coachMode==='exam';
  const syncKey=`${live.code}:${live.you}:${wantExam?1:0}`;
  if(Boolean(live.examMode)!==wantExam&&lastExamSyncKey!==syncKey){
   lastExamSyncKey=syncKey;
   const targetCode=live.code,targetSeat=live.you;
   void api(`/api/rooms/${targetCode}/exam-mode`,{enabled:wantExam}).then((next:Env)=>{
    if(live?.code===targetCode&&live.you===targetSeat&&!updateBotState(next)){
     if(replaying)live=next;else accept(next);
    }
   }).catch(()=>{if(lastExamSyncKey===syncKey)lastExamSyncKey=''});
  }
 }
 $: showForceUndoControls=match&&!!live?.started&&!spectating&&live.you>=0&&!live.botSeats?.includes(live.you);
 $: localExamMode=$aiCoach.coachMode==='exam';
 $: canForceUndoReplay=showForceUndoControls&&replaying&&!!live?.forceUndo?.canForceTo&&!live.forceUndo.pending&&!!live.forceUndo.validTargets?.includes(replaySeq)&&(!!live.forceUndo.requiresConsent||(!live.forceUndo.blockedByExam&&!localExamMode));
 $: forceUndoNotice=live?.forceUndo?.notice&&live.forceUndo.notice.id!==dismissedForceUndoNoticeId?live.forceUndo.notice:null;
 function openForceUndoStep(){
  const fu=live?.forceUndo;
  if(!live||!fu||!fu.available||fu.pending||busy||replaying)return;
  if(!fu.requiresConsent&&(fu.blockedByExam||localExamMode)){error='实战考核模式下禁用强制撤回';return}
  closeCardHover();
  forceUndoConfirm={mode:'force-step',targetSeq:fu.defaultTarget,targetTurn:fu.defaultTurn??0,stepsReverted:Math.max(1,fu.defaultSteps),includesOthers:!!fu.includesOthers,requiresConsent:fu.requiresConsent,isReplayTarget:false};
 }
 function openForceUndoReplay(){
  const fu=live?.forceUndo;
  if(!live||!fu||!canForceUndoReplay||busy)return;
  closeCardHover();
  const valid=fu.validTargets||[];
  const idx=valid.indexOf(replaySeq);
  const stepsApprox=idx>=0?Math.max(1,valid.length-idx):Math.max(1,live.seq-replaySeq);
  forceUndoConfirm={mode:'force-to',targetSeq:replaySeq,targetTurn:replayTurn,stepsReverted:stepsApprox,includesOthers:true,requiresConsent:fu.requiresConsent,isReplayTarget:true};
 }
 async function answerForceUndoConfirm(proceed:boolean){
  const spec=forceUndoConfirm;
  forceUndoConfirm=null;
  if(!proceed||!spec||!live||live.you<0||busy)return;
  const code=live.code,seat=live.you,expected=live.seq;
  busy=true;error='';
  try{
   const nextRoom:Env=await api(`/api/rooms/${code}/force-undo`,{id:crypto.randomUUID(),mode:spec.mode,targetSeq:spec.targetSeq,examMode:$aiCoach.coachMode==='exam'});
   if(nextRoom.seq>expected){
    resetEvalLifecycles();
    pruneCoachHistoryAfterForceUndo(spec.targetSeq,code,seat);
    markExamCompromised(code,seat,'本局使用过强制撤回');
    if(nextRoom.forceUndo?.notice?.id)lastHandledForceUndoNoticeId=nextRoom.forceUndo.notice.id;
    accept(nextRoom);
   }else{
    if(!updateBotState(nextRoom)){if(replaying)live=nextRoom;else accept(nextRoom)}
   }
  }catch(e){error=e instanceof Error?e.message:String(e);if(match)await refresh()}finally{busy=false}
 }
 async function respondForceUndo(decision:'approve'|'reject'|'cancel'){
  const pend=live?.forceUndo?.pending;
  if(!live||!pend||busy)return;
  const code=live.code,seat=live.you,expected=live.seq,targetSeq=pend.targetSeq;
  busy=true;error='';
  try{
   const nextRoom:Env=await api(`/api/rooms/${code}/force-undo/respond`,{requestId:pend.id,decision});
   if(nextRoom.seq>expected){
    resetEvalLifecycles();
    pruneCoachHistoryAfterForceUndo(targetSeq,code,seat);
    if(nextRoom.forceUndo?.notice?.id)lastHandledForceUndoNoticeId=nextRoom.forceUndo.notice.id;
    accept(nextRoom);
   }else{
    if(!updateBotState(nextRoom)){if(replaying)live=nextRoom;else accept(nextRoom)}
   }
  }catch(e){error=e instanceof Error?e.message:String(e);if(match)await refresh()}finally{busy=false}
 }
 function accept(e:Env){
  const prevLiveForSettle=live;
  const activeSeqForSettle=$aiCoach.activeSequence;
  const modeForSettle=$aiCoach.coachMode;
  const isRemoteForceUndo=
   match&&
   !!prevLiveForSettle&&
   e.code===prevLiveForSettle.code&&
   e.seq>prevLiveForSettle.seq&&
   e.forceUndo?.notice?.kind==='approved'&&
   e.forceUndo.notice.id!==lastHandledForceUndoNoticeId;
  if(isRemoteForceUndo&&e.forceUndo?.notice){
   lastHandledForceUndoNoticeId=e.forceUndo.notice.id;
   resetEvalLifecycles();
   pruneCoachHistoryAfterForceUndo(e.forceUndo.notice.targetSeq??0,e.code,e.you);
   if(e.you>=0&&e.forceUndoUsed)markExamCompromised(e.code,e.you,'本局使用过强制撤回');
  }
  const becameIrreversibleRemotely=
   match&&
   !sendingCommand&&
   !isRemoteForceUndo&&
   !!prevLiveForSettle&&
   e.code===prevLiveForSettle.code&&
   e.you===prevLiveForSettle.you&&
   e.you>=0&&
   e.seq>prevLiveForSettle.seq&&
   !!activeSeqForSettle&&
   activeSeqForSettle.steps.length>0&&
   (e.state?.phase==='ended'||(!!prevLiveForSettle.undo?.canUndo&&!e.undo?.canUndo))&&
   (modeForSettle==='winrate'||modeForSettle==='coach');
  if(match&&e.started&&!live?.started)lobbyOpen=false;if(e.code!==live?.code||e.you!==live?.you){resetEvalLifecycles();clearCoachState();if(match&&e.code&&e.you>=0){restoreRoomCoachHistory(e.code,e.you,e.seq)}}else if(e.state?.phase==='ended'){setLastCoachFeedback(null)}if(confirmationAnswer&&(e.code!==live?.code||e.seq!==live?.seq||e.you!==live?.you))answerConfirmation(false);if(e.code!==view?.code||e.you!==view?.you)viewedSeat=null;const oldState=view?.state,oldPending=oldState?.pending.find(q=>q.player===oldState.you),newPending=e.state?.pending.find(q=>q.player===e.you);const preservePicks=e.code===view?.code&&e.you===view?.you&&['keep','discard'].includes(newPending?.kind||'')&&JSON.stringify(oldPending)===JSON.stringify(newPending)&&JSON.stringify(oldState?.players[e.you]?.hand)===JSON.stringify(e.state?.players[e.you]?.hand);const previousPicks=picks;
 const newInput=e.state?.resolution?.input?.kind;
 if(newInput==='storeCard'&&newInput!==oldState?.resolution?.input?.kind){trayTab='hand';handOpen=true}
 const objectiveChoice=newPending?.kind==='objective'||newInput==='adapt';
 const wasObjective=oldPending?.kind==='objective'||oldState?.resolution?.input?.kind==='adapt';
 if(objectiveChoice&&(!wasObjective||e.you!==view?.you)){trayTab='objectives';handOpen=true}
 else if(['keep','discard'].includes(newPending?.kind||'')&&!preservePicks){trayTab='hand';handOpen=true}
 if(e.you!==view?.you||e.code!==view?.code)closeCardHover();const previousAnimal=e.code===view?.code&&e.you===view?.you&&oldState?.turn===e.state?.turn&&find(selected)?.kind==='animal'&&(e.state?.players[e.you]?.hand.includes(selected)||e.state?.display.includes(selected))?selected:'';boost=0;extraBoost=0;housingMethod='enclosure';housingKey='';migrationHousingKey='';migrationSource={ready:true};releaseSource={ready:true};marketPicks=[];animalWaiver=false;animalExtraPayment=false;animalWaiverRequirement='';if(!e.state?.partnerOptions?.includes(partnerChoice))partnerChoice=e.state?.partnerOptions?.[0]||'';if(!e.state?.projects.some(q=>q.id===project))project=e.state?.projects[0]?.id||'';buildingKind='enclosure';buildSize=Math.max(1,Math.min(2,e.state?.resolution?.remaining||2));buildAnchor=null;buildHover=null;bonusBuildTarget='';buildRotation=0;buildFlip=false;live=e;view=e;replaying=false;camouflageSource='';ignoredRequirement='';continentTarget=e.state?.resolution?.input?.cards?.[0]||'';selected=previousAnimal;university=e.state?.exercise==='marine-university'?'animal:primate':e.state?.exercise==='marine-university-skip'?'animal:sea_animal':e.state?.universityOptions?.[0]||'';picks=preservePicks?previousPicks:[];cells=[];discardBoost='';useBonus='';spendCardTokens=[];repeatBoost=0;const free=e.state?.players[e.you]?.enclosures.find(x=>!x.animal&&x.kind==='enclosure');enclosure=free?.id||e.state?.players[e.you]?.enclosures.at(-1)?.id||1;sponsorDiscard='';useSponsorDiscount=false;associationExtraWorkers=0;if(['marineSponsorFour','mark','sharkAttack','storeCard','migration'].includes(e.state?.resolution?.input?.kind||''))selected='';
 if(becameIrreversibleRemotely&&activeSeqForSettle){
  const seqSnap={...activeSeqForSettle,steps:[...activeSeqForSettle.steps]};
  const triggerReason=e.state?.phase==='ended'?'终局结算':'不可撤回节点';
  const turnLabel=sequenceTurnLabel(prevLiveForSettle?.state);
  startActiveSequence(e.seq,null,null,null);
  void runEvalOnlyAfterMove({room:e,code:e.code,seat:e.you,seqAfter:e.seq,crossedIrreversible:true,triggerReason,turnLabel,seqSnap,coachModeNow:modeForSettle});
 }
}
 async function start(id:string){busy=true;error='';try{const d=await api(`/api/exercises/${id}`,{});token=d.token;localTokens=d.localTokens||[];accept(d.room);pickerOpen=false;localStorage.setItem('arknova-exercise',JSON.stringify({code:d.room.code,token,localTokens}));}catch(e){error=String(e)}finally{busy=false}}
 let irreversibleReason='';let confirmationAnswer:((value:boolean)=>void)|null=null;
 function answerConfirmation(value:boolean){irreversibleReason='';const resolve=confirmationAnswer;confirmationAnswer=null;resolve?.(value)}
 async function send(command:Record<string,unknown>){
  if(!live||live.you<0||replaying||busy)return false;
  const code=live.code,expected=live.seq,seat=live.you,preLive=live,modeNow=$aiCoach.coachMode,budgetModeNow=$aiCoach.coachBudgetMode;
  const initialPreHint=getCachedPreHint(code,seat,expected);
  const initialSilent=$aiCoach.silentPreHint;
  let confirmedIrreversible=false;
  busy=true;sendingCommand=true;error='';
  try{
   if(command.kind!=='confirmTurn'&&command.kind!=='undo'){
    const preview=await api('/api/rooms/'+code+'/command-preview',{expected,command});
    if(preview.requiresConfirmation){closeCardHover();irreversibleReason=preview.reason;const proceed=await new Promise<boolean>(resolve=>confirmationAnswer=resolve);if(!proceed)return false;confirmedIrreversible=true;}
   }
   if(!live||live.code!==code||live.seq!==expected||live.you!==seat||replaying){error='局面已更新，请重新选择操作';return false;}
   const nextRoom:Env=await api('/api/rooms/'+code+'/commands',{expected,id:crypto.randomUUID(),command});
   // Re-read preHint AFTER command-preview & commands finish: serialized py_room_worker often
   // completes an already-in-flight silent pre-hint right before POST /commands resolves!
   const preHint=getCachedPreHint(code,seat,expected)??initialPreHint;
   const preRoot=preHint?extractRootWinrate(preHint):null;
   const prevWinrate=(initialSilent?.seq===expected?initialSilent.winrate:null)??preRoot?.winrate??null;
   const prevRank=preRoot?.expectedRank??null;
   if(command.kind==='undo'){
    stepEvalAbortCtrl?.abort();stepEvalAbortCtrl=null;stepEvalReqCounter+=1;
    setSequenceSettling(settlePendingCount>0);setLastCoachFeedback(null);
    if(command.mode==='turn'||command.mode==='venom-restart'||!nextRoom.undo?.canUndo){
     const undoneSeqs=[...($aiCoach.activeSequence?.steps.map(st=>st.seqAfter)??[]),preLive.seq];
     abortSettlementsForSeqs(undoneSeqs);
     for(const sq of undoneSeqs){seqPostWinrateCache.delete(sq);stepEvalContextMap.delete(sq);}
     rollbackUndoableWinrateEntries(undoneSeqs);
     // Preserve the turn's anchorWinrate / anchorExpectedRank when resetting on undo!
     resetActiveSequence(nextRoom.seq);
    }else{
     const popped=$aiCoach.activeSequence?.steps.at(-1);
     const undoneSeqs=popped?[popped.seqAfter,preLive.seq]:[preLive.seq];
     abortSettlementsForSeqs(undoneSeqs);
     for(const sq of undoneSeqs){seqPostWinrateCache.delete(sq);stepEvalContextMap.delete(sq);}
     rollbackUndoableWinrateEntries(undoneSeqs);
     popActiveSequenceStep(nextRoom.seq);
    }
    if(match&&code&&seat>=0){
     persistRoomCoachHistory(code,seat);
    }
   }else if(match&&preLive.you>=0&&modeNow!=='exam'&&command.kind==='confirmTurn'&&preLive.engine!=='python'&&preLive.state?.awaitingConfirmation){
    // Go-engine turn confirmation closes the reversible chain cleanly.
    const activeNow=$aiCoach.activeSequence;
    const seqSnap=activeNow&&activeNow.steps.length>0?{...activeNow,steps:[...activeNow.steps]}:null;
    startActiveSequence(nextRoom.seq,null,null,null);
    if(seqSnap&&(modeNow==='winrate'||modeNow==='coach')){
     const triggerReason=nextRoom.state?.phase==='ended'?'终局结算':'确认结束回合';
     const turnLabel=sequenceTurnLabel(preLive.state);
     void runEvalOnlyAfterMove({room:nextRoom,code,seat,seqAfter:nextRoom.seq,crossedIrreversible:true,triggerReason,turnLabel,seqSnap,coachModeNow:modeNow});
    }
   }else if(match&&preLive.you>=0&&modeNow!=='exam'&&command.kind!=='confirmTurn'){
    const evalRes=preHint?evaluatePlayerMove(command,preLive,preHint,nextRoom,find):null;
    const summary=evalRes?.chosenSummary??shortCmdSummary(command,preLive.state);
    if(!$aiCoach.activeSequence||($aiCoach.activeSequence.steps.length===0&&$aiCoach.activeSequence.anchorSeq!==expected)){
     startActiveSequence(expected,prevWinrate,prevRank,preRoot?.headSource??null);
    }
    const stepRec=evaluateSequenceStep(command,preLive,preHint,nextRoom.seq,nextRoom,find);
    if(stepRec.matchedBy==='unmatched'||stepRec.grade==='unknown'){
     stepEvalContextMap.set(nextRoom.seq,{command,preLive,nextRoom,coachModeNow:modeNow,budgetModeNow});
    }
    appendSequenceStep(stepRec);
    // RT-78: Never finalize/reveal AI top-1 while the player can STILL undo (e.g. simultaneous objective pick)!
    const crossedIrreversible=nextRoom.state?.phase==='ended'||confirmedIrreversible||!nextRoom.undo?.canUndo;
    const triggerReason=nextRoom.state?.phase==='ended'?'终局结算':confirmedIrreversible?'不可撤回确认':!isMyDecision(nextRoom)?'交由对手/休息':'不可撤回节点';
    const turnLabel=sequenceTurnLabel(preLive.state);
    const seqSnap=crossedIrreversible&&$aiCoach.activeSequence?{...$aiCoach.activeSequence,steps:[...$aiCoach.activeSequence.steps]}:null;
    if(crossedIrreversible){
     startActiveSequence(nextRoom.seq,null,null,null);
    }
    if(modeNow!=='winrate'){
     if(evalRes){setLastCoachFeedback({seq:expected,grade:evalRes.grade,chosenSummary:summary,topSummary:evalRes.topSummary,scoreGap:evalRes.scoreGap,canUndoSeq:nextRoom.seq});}
     else{setLastCoachFeedback(null);}
    }else{
     setLastCoachFeedback(null);
    }
    if(modeNow==='winrate'||modeNow==='coach'){
     void runEvalOnlyAfterMove({room:nextRoom,code,seat,seqAfter:nextRoom.seq,crossedIrreversible,triggerReason,turnLabel,seqSnap,coachModeNow:modeNow});
    }
   }
   accept(nextRoom);return true;
  }catch(e){error=String(e);if(match)await refresh();return false}finally{sendingCommand=false;busy=false}
 }
 $: if(selected!==modifierCard){modifierCard=selected;animalExtraPayment=false;animalWaiverRequirement='';ignoredRequirement='';}
 function admit(){if(!housingValid||busy||replaying)return;send({kind:'choice',cards:[selected],useBonus,animalExtraPayment,...(animalWaiver?{animalWaiver:true,animalWaiverRequirement}:{}),...(camouflageSource?{camouflage:camouflageSource,ignoreRequirement:ignoredRequirement}:{}),...(housingMethod==='flock'?{mode:'flock'}:housingSpecial?{allocation:housingAllocation}:{enclosures:[Number(enclosure)]})});}
 async function changeSeat(seat:number){if(!live||!localTokens[seat]||busy)return;const previous=token;busy=true;error='';try{token=localTokens[seat];accept(await api('/api/rooms/'+live.code));remember();connect();}catch(e){token=previous;error=String(e)}finally{busy=false}}
 async function replay(at:number){if(!live)return;busy=true;error='';try{view=await api(`/api/rooms/${live.code}/replay?at=${at}`);replaying=at!==live.seq}catch(e){error=String(e)}finally{busy=false}}
 $: replayTurnStarts=(()=>{const map=new Map<number,number>([[0,0]]);for(const entry of live?.journal||[]){if(entry.undone)continue;const m=/^(\d+)\s*·/.exec(entry.message||'');if(!m)continue;const t=Number(m[1]);if(!Number.isFinite(t)||t<=0)continue;const startAt=Math.max(0,entry.seq-1);if(!map.has(t)||startAt<map.get(t)!)map.set(t,startAt)}return [...map.entries()].sort((a,b)=>a[0]-b[0]).map(([turn,seq])=>({turn,seq}))})();
 $: replaySeq=view?.seq??0;
 $: replayMaxSeq=live?.seq??0;
 $: replayTurn=s?.turn??0;
 $: finalTriggerInfo=(()=>{
  if(!s?.finalTriggered||s.phase==='ended')return null;
  const msgs=[...(s.messages||[]),...((view?.journal||[]).filter(e=>!e.undone).map(e=>e.message))];
  const hit=[...msgs].reverse().find(m=>/休息阶段触发终局|回合结束触发终局|休息中双轨相遇|本人回合结束时双轨相遇/.test(m));
  const isBreak=hit?/休息阶段触发终局|休息中双轨相遇/.test(hit):s.finalLeft>=s.players.length;
  const whoMatch=hit?.match(/（([^（）]+?)\s*过线/);
  const who=whoMatch?whoMatch[1]:'';
  const left=s.finalLeft>0?s.finalLeft:0;
  const modeLabel=isBreak?'休息阶段触发终局':'回合结束触发终局';
  const scopeLabel=isBreak?'所有玩家各有最后 1 回合':'其余玩家各有最后 1 回合';
  const leftLabel=left>0?`剩余 ${left} 个最后回合`:'正在进入终局计分';
  return {isBreak,who,left,modeLabel,scopeLabel,leftLabel,title:`${modeLabel}${who?`（${who} 过线 ≥100 分）`:''}：${scopeLabel}，当前${leftLabel}（含当前回合）。`};
 })();
 $: prevTurnSeq=(()=>{if(replaySeq<=0)return null;const prev=[...replayTurnStarts].reverse().find(c=>c.turn<replayTurn&&c.seq<replaySeq);if(prev)return prev.seq;const earlier=[...replayTurnStarts].reverse().find(c=>c.seq<replaySeq);return earlier?earlier.seq:0})();
 $: nextTurnSeq=(()=>{if(replaySeq>=replayMaxSeq)return null;const next=replayTurnStarts.find(c=>c.turn>replayTurn&&c.seq>replaySeq);if(next)return next.seq;const later=replayTurnStarts.find(c=>c.seq>replaySeq);return later?later.seq:replayMaxSeq})();
 onMount(()=>{soundAlert=localStorage.getItem('arknova-sound')==='1';if(match){incomingTransfer=new URLSearchParams(location.hash.slice(1)).get('transfer')||'';incomingRoom=new URLSearchParams(location.search).get('room')||'';}if(match&&/^[A-Fa-f0-9]{8}$/.test(new URLSearchParams(location.search).get('room')||''))lobbyOpen=true;(async()=>{try{[library,exercises,buildShapes,maps]=await Promise.all([api('/api/reference'),api('/api/exercises'),api('/api/building-shapes'),api('/api/maps')]);if(incomingTransfer)return;const restored=await restoreRoomSession<Env>(localStorage.getItem(sessionKey),match?localStorage.getItem('arknova-room-history'):null,match?new URLSearchParams(location.search).get('room'):null,async session=>{token=session.token;return await api(`/api/rooms/${session.code}`)});if(restored){token=restored.session.token;localTokens=restored.session.localTokens;accept(restored.room);remember();connect()}else token='';}catch(e){error=String(e)}})();const onVisible=()=>{if(match&&document.visibilityState==='visible')refresh()};document.addEventListener('visibilitychange',onVisible);return()=>{resetEvalLifecycles();answerConfirmation(false);destroyed=true;clearTimeout(reconnect);if(socket){socket.onclose=null;socket.close()}document.removeEventListener('visibilitychange',onVisible)}});
</script>
<svelte:window on:keydown={onGlobalKey}/>
<TurnAttention sound={soundAlert} alertKey={s?`${live?.code}:brk:${s.round}:fin:${s.finalTriggered}`:''} active={!!(match&&s&&!replaying&&!spectating&&!live?.botSeats?.includes(s.you)&&!['ended','exerciseComplete'].includes(s.phase)&&(pending?.player===s.you||!s.pending.length&&s.active===s.you))} turnKey={`${live?.code}:${s?.turn}:${s?.you}:${s?.phase}`}/>
<svelte:head><title>{match?t($locale,'本地对局 · 方舟动物园','Play · Ark Nova'):t($locale,'真实结算练习 · 方舟动物园','Rules Drills · Ark Nova')}</title></svelte:head>
<div class="exercise-shell bga-layout" class:room-screen={match&&(!live?.started||lobbyOpen)} use:boardMotion={{scope:[live?.code,s?.you,zooPlayer?.id,trayTab,handOpen,replaying].join(':')}}>
 <header class="table-header"><a class="brand" href="/table"><b>AN</b> {t($locale,'方舟动物园','Ark Nova')}</a>
 {#if match&&runtimeBot}<span class="runtime-bot-label" title={runtimeBot.warning||''}>{t($locale,'机器人：','Bot: ')}{runtimeBot.name}</span>{/if}
 {#if match}<span class="match-summary">{s?.players.length||'2–4'}{t($locale,' 人 · ','P · ')}{s?.ruleset==='marine'?t($locale,'海洋世界','Marine'):t($locale,'基础版','Base')}{s?' · '+(peaceful?t($locale,'和平','Peaceful'):t($locale,'标准','Std')):''}</span><span class="connection-status">{live?live.code+' · '+trServer(connection,$locale):t($locale,'私人桌面','Lobby')}</span>{/if}
 {#if s&&localTokens.length>1}<div class="seat-switch" aria-label={t($locale,'本机练习视角','Hotseat Perspective')}>{#each s.players as seat}<button class:active={s.you===seat.id} aria-label={t($locale,'切换第'+(seat.id+1)+'席视角','Switch to Seat '+(seat.id+1))} disabled={busy||replaying} on:click={()=>changeSeat(seat.id)}>{t($locale,`第${seat.id+1}席`,`P${seat.id+1}`)}</button>{/each}</div>{/if}
 {#if match}<button class="sound-toggle" aria-pressed={soundAlert} title={soundAlert?t($locale,'关闭回合/休息/终局提示音','Mute sound alerts'):t($locale,'开启回合/休息/终局提示音','Enable sound alerts')} on:click={toggleSoundAlert}>{soundAlert?t($locale,'🔔 音效开','🔔 Sound On'):t($locale,'🔕 音效关','🔕 Sound Off')}</button>{/if}<VisualStyleSwitch/><LocaleSwitch/><details class="table-menu"><summary>{t($locale,'菜单','Menu')}</summary><nav><a href="/setup">{t($locale,'地图与开局','Maps')}</a><a href="/table">{t($locale,'比赛布局','Table Preview')}</a><a href="/cards">{t($locale,'完整对应牌库','Card Library')}</a><a href="/play">{t($locale,'本地房间','Play')}</a><a href="/exercises">{t($locale,'结算练习','Drills')}</a></nav></details>
 {#if match&&live?.started}<button class="room-toggle" on:click={()=>lobbyOpen=!lobbyOpen}>{lobbyOpen?t($locale,'回到对局','Back to Table'):t($locale,'房间','Lobby')}</button>{:else if !match}<span class="ex-progress-pill" aria-label={t($locale,'规则演练进度','Drill progress')}>{t($locale,'已演练 ','Completed ')}{completedExerciseCount} / {exercises.length||94}</span><button class="sound-toggle ex-hint-toggle" type="button" aria-pressed={$aiCoach.exerciseShowHints} title={t($locale,'切换是否显示建议格子与槽位提示','Toggle suggested hex/slot hints')} on:click={toggleExerciseShowHints}>{$aiCoach.exerciseShowHints?t($locale,'教学提示格：开','Hints: On'):t($locale,'独立演练：开','Hints: Off')}</button><button class="room-toggle" on:click={()=>pickerOpen=true}>{t($locale,'切换练习','Switch Drill')}</button>{/if}</header>
 {#if match&&live?.started&&live.you>=0&&live.state?.phase!=='ended'&&live.botSeats?.includes(live.you)}<div class="takeover-notice" role="status"><span>{t($locale,'AI正在代你操作','AI is currently playing your seat')}</span><button class="primary" disabled={busy} on:click={reclaimControl}>{t($locale,'结束接管','Reclaim Seat')}</button><span>{t($locale,'点击后恢复真人操作','Click to resume manual play')}</span></div>{/if}
 {#if match&&live?.started&&live.forceUndo?.pending}{@const fu=live.forceUndo.pending}<div class="force-undo-banner" data-testid="force-undo-banner" role="alert">
  <span class="fu-text"><strong>⚠️ {t($locale,'强制撤回请求','Force Undo Request')}</strong> · {t($locale,`${fu.requesterName} 请求跨不可撤回节点回退 ${fu.stepsReverted} 步至第 ${fu.targetTurn} 回合（事件 #${fu.targetSeq}）${fu.includesOthers?'（将同时回退之后其他玩家操作）':''}`,`${fu.requesterName} requests force-undoing ${fu.stepsReverted} step(s) to Turn ${fu.targetTurn} (Event #${fu.targetSeq})${fu.includesOthers?' (reverts subsequent player moves)':''}`)} · {t($locale,`已同意 ${fu.approvedSeats.length}/${fu.requiredSeats.length}`,`Approved ${fu.approvedSeats.length}/${fu.requiredSeats.length}`)}</span>
  <span class="fu-actions">
   {#if fu.needsYourVote}
    <button type="button" class="fu-approve" data-testid="force-undo-approve" disabled={busy} on:click={()=>respondForceUndo('approve')}>{t($locale,'同意强制撤回','Approve')}</button>
    <button type="button" class="fu-reject" data-testid="force-undo-reject" disabled={busy} on:click={()=>respondForceUndo('reject')}>{t($locale,'拒绝','Reject')}</button>
   {:else if fu.youApproved}
    <span class="fu-voted">{t($locale,'✓ 你已同意，等待其余真人对手','✓ Approved — waiting for others')}</span>
   {:else if fu.canCancel}
    <button type="button" class="fu-cancel" data-testid="force-undo-cancel" disabled={busy} on:click={()=>respondForceUndo('cancel')}>{t($locale,'取消请求','Cancel Request')}</button>
   {/if}
  </span>
 </div>{:else if match&&live?.started&&forceUndoNotice}<div class="force-undo-notice" class:rejected={forceUndoNotice.kind==='rejected'} class:approved={forceUndoNotice.kind==='approved'} data-testid="force-undo-notice" role="status"><span>{forceUndoNotice.kind==='approved'?'✓ ':forceUndoNotice.kind==='rejected'?'✕ ':'ℹ '}{trServer(forceUndoNotice.message,$locale)}</span><button type="button" aria-label={t($locale,'关闭强制撤回提示','Dismiss notice')} on:click={()=>dismissedForceUndoNoticeId=forceUndoNotice.id}>×</button></div>{/if}
 {#if match&&(!live?.started||lobbyOpen)}<MatchLobby catalog={maps} room={live} {token} onroom={acceptRoom} onnewroom={newRoom}/>{/if}
 {#if error}<p class="error" role="alert">{trServer(error,$locale)}</p>{/if}
 {#if s&&p&&zooPlayer&&(!match||!lobbyOpen)}
 <div class="turn-bar" class:hand-selection={pending?.kind==='keep'||pending?.kind==='discard'}><span class="dot"></span><strong>{s.phase==='ended'?t($locale,'对局结束，可以回放整局','Match ended — replay available'):s.phase==='exerciseComplete'?t($locale,'本题结算完成','Drill completed'):replaying?t($locale,'正在回看历史局面','Viewing replay snapshot'):spectating?t($locale,'观战模式 · ','Spectating · ')+(s.pending.length?t($locale,'等待玩家完成选择','Waiting for player choice'):t($locale,'等待 '+s.players[s.active].name+' 行动','Waiting for '+s.players[s.active].name)):s.awaitingConfirmation?t($locale,'行动完成，请确认结束回合','Action complete — confirm end of turn'):pendingReason?(simultaneousChoice&&['keep','discard','objective'].includes(pending?.kind||'')?`${trServer(pendingReason,$locale)}${t($locale,'（多人同时选择）',' (simultaneous)')}`:trServer(pendingReason,$locale)):(match?(s.pending.length?t($locale,'等待其他玩家完成选择','Waiting for other player'):s.active===s.you?t($locale,'你的回合 · 选择行动卡或手牌','Your turn — pick an action card or hand card'):t($locale,'等待 '+s.players[s.active].name+' 行动','Waiting for '+s.players[s.active].name)):t($locale,`点击开始${label(exercise?.action||'animals')}行动`,`Start ${labelL(exercise?.action||'animals','en')} action`))}</strong>{#if finalTriggerInfo}<span class="final-round-pill" class:from-break={finalTriggerInfo.isBreak} role="status" title={trServer(finalTriggerInfo.title,$locale)}>🏁 {trServer(finalTriggerInfo.modeLabel,$locale)}{finalTriggerInfo.who?` (${finalTriggerInfo.who})`:''} · {trServer(finalTriggerInfo.leftLabel,$locale)}</span>{/if}{#if !spectating&&r?.input?.kind!=='venomRepair'}<UndoControls status={live?.undo} forceUndo={live?.forceUndo} showForceUndo={showForceUndoControls} {localExamMode} disabled={busy||replaying} bind:confirmTurn onundo={mode=>send({kind:'undo',mode})} onforceundo={openForceUndoStep}/>{/if}{#if match&&live?.started}<TrainingAssist room={live} {token} {busy} {replaying} resolveCard={find} onhighlight={v=>hintHighlight=v} onreplay={replay} onroom={next=>{if(live?.code===next.code&&!updateBotState(next))accept(next)}}/>{/if}<small>{t($locale,'事件 ','Event ')}{view?.seq} / {live?.seq}</small></div>
 {#if r?.proofHand?.length}<details class="public-hand-proof" open><summary>{t($locale,`第${r.player+1}席 · 动物2已公开的手牌证明`,`Seat ${r.player+1} · Revealed Hand Proof (Animals 2)`)}</summary><div class="proof-cards">{#each r.proofHand as id}{#if find(id)}<TableCard card={find(id)!} onselect={()=>detail=find(id)!}/>{/if}{/each}</div></details>{/if}
 {#if match&&!spectating&&!replaying&&($aiCoach.coachMode==='winrate'||$aiCoach.coachMode==='coach')&&$aiCoach.lastSequenceEval&&!($aiCoach.coachMode==='winrate'&&live?.undo?.canUndo&&$aiCoach.lastSequenceEval.endSeq===live.seq)}{@const ev=$aiCoach.lastSequenceEval}<div class={`ai-feedback-banner ai-seq-banner ${winrateToneClass(ev.overallGrade)}`} data-testid="table-coach-feedback" role="status" aria-live="polite"><div class="ai-seq-main"><span class="ai-fb-text"><strong>{winrateGradeText(ev.overallGrade,$locale)}</strong> · {ev.stepCount>1?t($locale,`刚完成 ${ev.stepCount} 步动作`,`Completed ${ev.stepCount} steps`):t($locale,`上一步「${ev.steps[0]?.moveSummary||'操作'}」`,`Last: "${trServer(ev.steps[0]?.moveSummary||'Move','en')}"`)} · {seqWinrateSummary(ev,$aiCoach.lastHintMeta?.nPlayers??s.players.length,$locale)}{#if ev.headNote} · <em>{trServer(ev.headNote,$locale)}</em>{/if}{#if ev.agreementPct!==null} · <span class="ai-seq-agree">{t($locale,'AI 吻合度 ','AI Match ')}<b>{ev.agreementPct}%</b>（{ev.top1Count}/{ev.evaluatedStepCount} {t($locale,'一选','Top-1')}{#if (ev.unmatchedStepCount||0)>0}，{ev.unmatchedStepCount} {t($locale,'步未比对','unmatched')}{/if}）</span>{:else if ev.evaluatedStepCount>0} · <span class="ai-seq-agree">{t($locale,'Top-K 外','Outside Top-K')}（{ev.top1Count}/{ev.evaluatedStepCount} {t($locale,'一选','Top-1')}{#if (ev.unmatchedStepCount||0)>0}，{ev.unmatchedStepCount} {t($locale,'步未比对','unmatched')}{/if}）</span>{/if}</span><span class="ai-fb-actions">{#if ev.steps.length>0}<button type="button" on:click={toggleSequenceDetails}>{ev.showDetails?t($locale,'收起明细','Hide Details'):t($locale,`📋 明细 (${ev.stepCount})`,`📋 Steps (${ev.stepCount})`)}</button>{/if}{#if live?.undo?.canUndo}<button type="button" disabled={busy} on:click={()=>send({kind:'undo',mode:'step'})}>{t($locale,'↺ 撤回对比','↺ Undo')}</button>{/if}<button type="button" aria-label={t($locale,'关闭动作序列评估','Close sequence evaluation')} on:click={()=>setLastSequenceEval(null)}>×</button></span></div>{#if ev.showDetails&&ev.steps.length>0}<ol class="ai-seq-details">{#each ev.steps as st}<li>{trServer(st.moveSummary,$locale)}{#if st.grade==='top1'} · {t($locale,'一选 100%','Top-1 100%')}{:else if st.agreementScore!==null} · {t($locale,'吻合 ','Match ')}{st.agreementScore}%{:else if st.outsideTopK} · {t($locale,'Top-K 外','Outside Top-K')}{:else} · {t($locale,'未比对','Unmatched')}{/if}{#if st.stepDelta!==null} · <em>{st.stepDelta>=0?'+':''}{st.stepDelta.toFixed(1)}%</em>{/if}{#if st.grade!=='top1'&&st.top1Label} · <span class="ai-seq-alt">{t($locale,'AI首选「','AI #1: "')}{trServer(st.top1Label,$locale)}{t($locale,'」','"')}</span>{/if}</li>{/each}</ol>{/if}</div>{:else if match&&!spectating&&!replaying&&s.phase!=='ended'&&($aiCoach.coachMode==='winrate'||$aiCoach.coachMode==='coach')&&$aiCoach.lastWinrateDelta&&!($aiCoach.coachMode==='winrate'&&live?.undo?.canUndo&&$aiCoach.lastWinrateDelta.seq===live.seq)}<div class={`ai-feedback-banner ${winrateToneClass($aiCoach.lastWinrateDelta.grade)}`} data-testid="table-coach-feedback" role="status" aria-live="polite"><span class="ai-fb-text"><strong>{winrateGradeText($aiCoach.lastWinrateDelta.grade,$locale)}</strong> · {t($locale,`上一步「${$aiCoach.lastWinrateDelta.moveSummary}」`,`Last: "${trServer($aiCoach.lastWinrateDelta.moveSummary,'en')}"`)} · {(($aiCoach.lastHintMeta?.nPlayers??s.players.length)>=3?t($locale,'夺冠率','1st-Place %'):t($locale,'胜率','Winrate'))} {#if $aiCoach.lastWinrateDelta.prevWinrate!==null}{$aiCoach.lastWinrateDelta.prevWinrate.toFixed(1)}%{' '}→{' '}{/if}<b>{$aiCoach.lastWinrateDelta.nextWinrate.toFixed(1)}%</b>{#if $aiCoach.lastWinrateDelta.delta!==null}{' '}<em>({$aiCoach.lastWinrateDelta.delta>=0?'+':''}{$aiCoach.lastWinrateDelta.delta.toFixed(1)}%)</em>{/if}{#if $aiCoach.lastWinrateDelta.showTopAlternative&&$aiCoach.lastWinrateDelta.topLabel} · {t($locale,'AI 上步首选「','AI #1: "')}{trServer($aiCoach.lastWinrateDelta.topLabel,$locale)}{t($locale,'」','"')}{/if}</span><span class="ai-fb-actions">{#if $aiCoach.lastWinrateDelta.topLabel&&$aiCoach.lastWinrateDelta.grade!=='top1'}<button type="button" on:click={toggleRevealLastAlternative}>{$aiCoach.lastWinrateDelta.showTopAlternative?t($locale,'隐藏首选','Hide #1'):t($locale,'👀 看上步 AI 首选','👀 Show AI #1')}</button>{/if}{#if live?.undo?.canUndo}<button type="button" disabled={busy} on:click={()=>send({kind:'undo',mode:'step'})}>{t($locale,'↺ 撤回对比','↺ Undo')}</button>{/if}<button type="button" aria-label={t($locale,'关闭胜率反馈','Close winrate feedback')} on:click={()=>setLastWinrateDelta(null)}>×</button></span></div>{:else if match&&!spectating&&!replaying&&s.phase!=='ended'&&$aiCoach.coachMode!=='winrate'&&$aiCoach.coachMode!=='exam'&&$aiCoach.lastCoachFeedback}<div class="ai-feedback-banner" data-testid="table-coach-feedback" class:top1={$aiCoach.lastCoachFeedback.grade==='top1'} class:good={$aiCoach.lastCoachFeedback.grade==='good'} class:diverge={$aiCoach.lastCoachFeedback.grade==='diverge'} role="status" aria-live="polite"><span class="ai-fb-text"><strong>{$aiCoach.lastCoachFeedback.grade==='top1'?t($locale,'✨ 一选吻合','✨ AI Top-1 Match'):$aiCoach.lastCoachFeedback.grade==='good'?t($locale,'👍 好手','👍 Good Move'):t($locale,'💡 与 AI 偏好不同','💡 Differs from AI')}</strong> · {t($locale,`你走了「${$aiCoach.lastCoachFeedback.chosenSummary}」`,`You played "${trServer($aiCoach.lastCoachFeedback.chosenSummary,'en')}"`)}{#if $aiCoach.lastCoachFeedback.grade==='diverge'&&$aiCoach.lastCoachFeedback.topSummary} · {t($locale,'AI 一选「','AI #1: "')}{trServer($aiCoach.lastCoachFeedback.topSummary,$locale)}{t($locale,'」','"')}{/if}{#if $aiCoach.lastCoachFeedback.scoreGap!==undefined&&Number.isFinite($aiCoach.lastCoachFeedback.scoreGap)&&$aiCoach.lastCoachFeedback.grade==='diverge'} <em>({t($locale,'差 ','gap ')}{Math.abs($aiCoach.lastCoachFeedback.scoreGap).toFixed(2)})</em>{/if}</span><span class="ai-fb-actions">{#if live?.undo?.canUndo}<button type="button" disabled={busy} on:click={()=>send({kind:'undo',mode:'step'})}>{t($locale,'↺ 撤回对比','↺ Undo')}</button>{/if}<button type="button" aria-label={t($locale,'关闭本步教练反馈','Close coach feedback')} on:click={()=>setLastCoachFeedback(null)}>×</button></span></div>{/if}
 <div class="table-layout"><div class="bga-action-bar" class:controls-expanded={controlsExpanded||capacityAllocating} class:hand-selection={pending?.kind==='keep'||pending?.kind==='discard'}>{#if !spectating}<button class="control-expander" aria-expanded={controlsExpanded||capacityAllocating} disabled={capacityAllocating} title={capacityAllocating?t($locale,'特殊馆容量分配期间自动展开，结算完成后自动收起','Auto-expanded during special enclosure allocation'):t($locale,'切换行动栏展开状态','Toggle action dock')} aria-controls="table-action-controls" on:click={()=>controlsExpanded=!controlsExpanded}>{capacityAllocating?t($locale,'自动展开','Auto'):controlsExpanded?t($locale,'收起操作','Collapse'):t($locale,'展开操作','Expand')}<svg viewBox="0 0 16 16" aria-hidden="true"><path d={controlsExpanded||capacityAllocating?'m4 10 4-4 4 4':'m4 6 4 4 4-4'}/></svg></button>{/if}<section id="table-action-controls" class="control" class:ended-dock={s.phase==='ended'} class:exercise-done-dock={s.phase==='exerciseComplete'} tabindex="-1" use:watchCapacityAllocation>{#if spectating}<p class="spectator-mode">{t($locale,'观战模式 · 可以查看公共卡牌、动物园和对局记录。','Spectator mode — inspect public cards, zoos, and log.')}</p>{:else}{#if !match&&s.phase!=='exerciseComplete'}<details class="exercise-instructions"><summary>ℹ {exercise?.title}</summary><p>{exercise?.goal}</p></details>{/if}
   {#if replaying}<div class="replay-bar-actions"><button class="primary" on:click={()=>{view=live;replaying=false}}>{t($locale,'回到最新局面','Back to Live')}</button>{#if canForceUndoReplay}<button type="button" class="replay-force-undo" data-testid="replay-force-undo-btn" disabled={busy} on:click={openForceUndoReplay}>{live?.forceUndo?.requiresConsent?t($locale,'请求强制撤回到此局面','Request Force Undo to Here'):t($locale,'强制撤回到此局面','Force Undo to Here')}</button>{/if}</div>
   {:else if s.phase==='ended'}<div class="match-results"><h2>{t($locale,'本局计分（100分制）','Final Scoring (100-Point Scale)')}</h2><div class="result-scores">{#each [...s.players].sort((a,b)=>b.score-a.score) as seat}{@const info=playerScoreSummary(seat)}<article><strong>{seat.name}</strong><b>{seat.score}</b><span>{t($locale,`魅力 ${seat.appeal} · 保护点数 ${seat.conservation} · 钱币 ${seat.money}`,`Appeal ${seat.appeal} · CP ${seat.conservation} · Money ${seat.money}`)}</span><small class="score-formula">{t($locale,`100分制：100 + ${seat.appeal} − ${info.threshold} = ${seat.score} 分`,`100 + ${seat.appeal} − ${info.threshold} = ${seat.score}`)}</small>{#if info.endCardCons||info.sponsorCons||info.sponsorApp}<small class="score-bonuses">{t($locale,`终局卡 +${info.endCardCons} 保 · 赞助 +${info.sponsorCons} 保 / +${info.sponsorApp} 魅`,`Endgame +${info.endCardCons} CP · Sponsors +${info.sponsorCons} CP / +${info.sponsorApp} Ap`)}</small>{/if}</article>{/each}</div><details open><summary>{t($locale,'终局计分卡牌与赞助商计分明细','Endgame & Sponsor Scoring Breakdown')}</summary>{#each s.scoreDetails||[] as result}<p>{s.players[result.player].name} · {result.id} {cardNameL(find(result.id),$locale)}：{t($locale,`计数 ${result.metric??0}，保护点数 +${result.conservation??0}，魅力 +${result.appeal??0}`,`metric ${result.metric??0}, +${result.conservation??0} CP, +${result.appeal??0} Appeal`)}</p>{:else}<p>{t($locale,'本局无额外终局计分卡/赞助商加分项。','No additional endgame/sponsor scoring bonuses.')}</p>{/each}</details><MatchStatistics state={s} {library} room={live?.code||''} {token}/><p>{t($locale,'试玩结果可用于复盘；全卡组合一致性核验尚未完成。','Match records can be reviewed with AI post-game analysis.')}</p><button on:click={newRoom}>{t($locale,'新建下一局','New Match')}</button></div>
   {:else if s.phase==='exerciseComplete'}<div class="exercise-complete-box"><div class="exercise-complete-head"><div class="complete">✓ 规则结算演练完成（已演练 {completedExerciseCount} / {exercises.length||94}）</div><div class="exercise-complete-actions"><button class="primary" disabled={busy} on:click={()=>start(s!.exercise)}>重新演练</button>{#if nextUncompletedExercise}<button class="primary" disabled={busy} on:click={()=>start(nextUncompletedExercise.id)}>下一道未演练：{nextUncompletedExercise.title}</button>{/if}</div></div>{#if exercise?.goal}<p class="exercise-goal-check"><strong>本题规则核对目标（{exercise.title}）：</strong>{exercise.goal}（纯 Go 沙盒仅校验合法规则结算，请对照右侧回放条自核目标要点）</p>{/if}<p class="exercise-complete-tip">每一步都由服务器执行。可以拖动右侧回放条，检查抽牌、即时收益、正常滑动和延后效果的先后顺序。</p></div>
   {:else if s.phase==='actionDraft'&&s.actionDraft}<ActionDraftChoice draft={s.actionDraft} players={s.players} you={s.you} {library} disabled={busy} onchoose={send}/>{:else if !pending&&s.pending.length>0}<p>{t($locale,`等待 ${waitingNames.join('、')} 完成选择。`,`Waiting for ${waitingNames.join(', ')} to choose.`)}{#if localTokens.length>1} {t($locale,'本机练习可用上方按钮切换；每次仅显示当前席位的私密信息。','Use the seat switcher above for hotseat play.')}{/if}</p>{#if simultaneousStatus.length>1}<div class="simultaneous-status" aria-label={t($locale,'多人选择进度','Simultaneous Choice Status')}>{#each simultaneousStatus as st}<span class:ready={!st.waiting}>{st.name} · {st.waiting?t($locale,'选择中','Choosing'):s.phase==='setup'?t($locale,'已确认','Ready'):t($locale,'已完成','Done')}</span>{/each}</div>{/if}
 {:else if s.awaitingConfirmation&&!r&&!pending}<p>{t($locale,'行动和延后效果已处理。确认后补充展示区，并交给下一位玩家；仍可使用手中的可选奖励板块。','Action resolved. Confirm to replenish display and pass turn (held bonus tiles can still be used).')}</p><button class="primary confirm-turn" disabled={busy||s.active!==s.you} on:click={()=>send({kind:'confirmTurn'})}>{t($locale,'确认结束回合','Confirm End Turn')}</button>
 {:else if match&&!pending&&s.active!==s.you}<p>{t($locale,`等待 ${s.players[s.active].name} 完成回合。你可以查看手牌说明、对手动物园和历史记录。`,`Waiting for ${s.players[s.active].name}. You may inspect cards, zoos, and log.`)}</p>
 {:else if match&&idle}<div class="match-action-picker" aria-label={t($locale,'选择本回合行动','Choose Turn Action')}>{#each p.actions as a,i}<div class="ai-action-wrap" class:ai-top1-wrap={aiTop1ActionKind===a.kind}>{#if aiTop1ActionKind===a.kind}<span class="ai-dock-top1-chip" data-testid="dock-ai-top1" aria-label={t($locale,'AI 一选推荐','AI Top-1 Pick')}>{t($locale,'★ AI 一选','★ AI #1')}</span>{/if}<ActionChoice card={actionReference(library,a.kind,a.variant,s.ruleset)} kind={a.kind} upgraded={a.upgraded} venom={!!a.venom} constricted={!!a.constricted} highlighted={!!hintHighlight?.actions.includes(a.kind)} disabled={busy} selected={rootAction===a.kind} caption={t($locale,'强度 ','Str ')+((p.actionStrengths?.[i]??i+1)+(rootAction===a.kind?boost+(discardBoost?1:0):0))} ariaLabel={t($locale,'选择行动 · ','Choose action · ')+labelL(a.kind,$locale)} onclick={()=>chooseRoot(a.kind)}/></div>{/each}</div><div class="root-action-detail">{#if rootCard?.venom||rootCard?.constricted}<div class="action-status-banner">{#if rootCard?.venom}<span class="banner-venom">{t($locale,'毒液：执行此行动卡可清除毒液；回合结束仍带毒须付 2 钱币','Venom: play this card to remove Venom, or pay 2 money at end of turn')}</span>{/if}{#if rootCard?.constricted}<span class="banner-constricted">{t($locale,'缠绕 −2：当前强度已减 2，执行整组行动后解除','Constriction -2: strength reduced by 2 until resolved')}</span>{/if}</div>{/if}<div class="boost-buttons" role="group" aria-label={t($locale,'使用X增强行动','Boost with X-tokens')}><span>{t($locale,'使用 X','Use X')}</span>{#each Array(Math.min(5,p.x)+1) as _,n}<button class:chosen={boost===n} aria-pressed={boost===n} aria-label={t($locale,`使用 ${n} 枚X`,`Use ${n} X`)} disabled={busy} on:click={()=>boost=n}>{n}</button>{/each}</div>{#if rootAction==='cards'&&rootCard?.variant===2}<button class="primary" disabled={busy||rootPower<1} on:click={()=>rootCommand()}>{t($locale,`开始卡牌2 · 先刨挖${rootCard.upgraded?'2':'1'}`,`Start Cards 2 · Dig ${rootCard.upgraded?'2':'1'}`)}</button>{:else if rootAction==='cards'}<button class="primary" disabled={busy||rootPower<1} on:click={()=>rootCommand()}>{t($locale,`${rootCard?.upgraded?'开始逐张取':'取'} ${drawCount} 张牌${rootCard?.variant!==1&&(rootCard?.upgraded?[0,0,1,0,1,1]:[0,1,0,1,0,1])[Math.max(0,Math.min(5,rootPower))]?'，再弃 1 张':''}`,`Draw ${drawCount}${rootCard?.variant!==1&&(rootCard?.upgraded?[0,0,1,0,1,1]:[0,1,0,1,0,1])[Math.max(0,Math.min(5,rootPower))]?', Discard 1':''}`)}</button><button disabled={busy||rootPower<rootSnapNeed||marketPicks.length<1||marketPicks.length>rootSnapLimit} on:click={()=>rootCommand('snap')}>{t($locale,'精选所选展示区卡牌 · 休息 +2','Snap Selected · Break +2')}</button>{:else}<button class="primary" disabled={busy||rootAction==='animals'&&!rootCard?.upgraded&&rootPower<2} on:click={()=>rootCommand()}>{t($locale,`开始${label(rootAction)}行动`,`Play ${labelL(rootAction,'en')}`)}</button>{#if rootAction==='sponsors'}<button disabled={busy} on:click={()=>rootCommand('money')}>{t($locale,`收入 +${rootPower*(rootCard?.upgraded?2:1)} · 休息 +${rootPower}`,`Break +${rootPower} · Gain ${rootPower*(rootCard?.upgraded?2:1)} Money`)}</button>{/if}{/if}<button class="take-x-action" disabled={busy||p.x>=5} title={p.x>=5?t($locale,'已持有5枚X，不能再选取X行动','Already at 5 X-tokens'):t($locale,'任意槽位均可取X；不执行牌面效果，也不使用X增强。第1位不改变牌序。','Gain 1 X-token and move this action card to slot 1.')} on:click={()=>send({kind:'action',action:rootAction,mode:'x',confirmTurn})}>{t($locale,`取 1 X · ${p.actions[0]?.kind===rootAction?'保持第1位':label(rootAction)+'移至第1位'}`,`Gain 1 X · ${p.actions[0]?.kind===rootAction?'Stay at 1':labelL(rootAction,'en')+' -> 1'}`)}</button></div>
 {:else if !r&&!pending}<p>{exercise?.description}</p>{#if p.discardBoostUnlocked&&!p.discardBoostUsed}<label>弃牌增强 +1<select bind:value={discardBoost}><option value="">不使用</option>{#each hand as c}<option value={c.id}>{c.id} · {c.name}</option>{/each}</select></label>{/if}{#if exerciseSnapIdle}<div class="exercise-snap-picker" data-testid="exercise-snap-picker"><p>捕捉目标（可选 {exerciseSnapLimit===2?'1–2':'1'} 张，也可直接点展示区卡牌）：{#if exerciseSnapSelectedIds.length}已选 {marketPicks.map(i=>`第${i+1}槽`).join('、')}{:else if exercise?.suggestedSlots?.length}默认建议 {exercise.suggestedSlots.map(i=>`第${i+1}槽`).join('、')}（可点击自选覆盖）{:else}请先选择展示区卡牌{/if}</p><CardChoices cards={exerciseSnapOptions} selected={exerciseSnapSelectedIds} disabled={busy} title="选择要捕捉的展示区卡牌" onselect={pickRootPublic}/></div>{/if}<button class="primary" disabled={busy||!exerciseSnapReady} on:click={beginCurrentAction}>开始{label(exercise?.action||'animals')}行动</button>
   {:else if pending?.kind==='conservationBonus'||pending?.kind==='reputationBonus'}<p>{trServer(pending.reason,$locale)}</p>{#each s.bonusTiles?.[pending.kind==='reputationBonus'?'reputation':String(pending.count)]||[] as id}<BonusTile {id} interactive={!busy} onclick={()=>send({kind:'choice',choice:id})}/>{/each}<button disabled={busy} on:click={()=>send({kind:'choice',choice:pending?.kind==='reputationBonus'?'appeal':'money'})}>{pending.kind==='reputationBonus'?t($locale,'改领1魅力','Take 1 Appeal Instead'):t($locale,'改领5钱币，保留公共奖励板块','Take 5 Money Instead')}</button>
   {:else if pending?.kind==='hunter'}<p>{t($locale,`狩猎 ${pending.count}：公开翻牌后，可以保留1张动物。未翻到动物时不会得到牌。`,`Hunter ${pending.count}: reveal cards from deck and keep 1 Animal (if any).`)}</p><button disabled={busy} class="primary" on:click={()=>send({kind:'choice',choice:'resolve'})}>{t($locale,'执行狩猎','Resolve Hunter')}</button><button disabled={busy} on:click={()=>send({kind:'choice',choice:'skip'})}>{t($locale,'跳过','Skip')}</button>
  {:else if pending?.kind==='huntPick'}<p>{t($locale,'从公开翻牌中保留至多1张动物：','Keep up to 1 revealed Animal:')}</p><CardChoices fullCard={true} cards={referencedCards(s.revealed.filter(id=>find(id)?.kind==='animal')).map(card=>({card,caption:t($locale,'保留此动物','Keep Animal'),disabled:busy}))} title={t($locale,'狩猎动物','Hunter Animals')} onselect={id=>send({kind:'choice',cards:[id]})}/><button disabled={busy} on:click={()=>send({kind:'choice',cards:[]})}>{t($locale,'不保留动物','Keep None')}</button>
  {:else if pending?.kind==='keep'||pending?.kind==='discard'}<div class="hand-selection-confirm"><span>{pending.kind==='keep'?t($locale,'保留','Keep'):t($locale,'弃置','Discard')} · {t($locale,'已选 ','Selected ')}<b>{picks.length} / {pending.count}</b> {t($locale,`张（其余 ${Math.max(0,hand.length-picks.length)} 张将${pending.kind==='keep'?'弃置':'保留'}）`,`(${Math.max(0,hand.length-picks.length)} will be ${pending.kind==='keep'?'discarded':'kept'})`)}</span><button class="primary" disabled={busy||picks.length!==pending.count} on:click={()=>send({kind:'choice',cards:picks})}>{pending.kind==='keep'?t($locale,`确认保留 ${pending.count} 张`,`Confirm Keep ${pending.count}`):t($locale,`确认弃置 ${pending.count} 张`,`Confirm Discard ${pending.count}`)}</button></div>{#if simultaneousChoice}<div class="simultaneous-status" aria-label={t($locale,'多人同时选择进度','Simultaneous Status')}>{#each simultaneousStatus as st}<span class:ready={!st.waiting}>{st.name} · {st.waiting?t($locale,'选择中','Choosing'):s.phase==='setup'?t($locale,'已确认','Ready'):t($locale,'已完成','Done')}</span>{/each}</div>{/if}
{:else if pending?.kind==='buildNext'}
   <div class="building-supply" aria-label={t($locale,'建筑供应','Building Supply')}>{#each [1,2,3,4,5].filter(n=>buildingAvailable('enclosure',n)) as n (n)}<BuildingChoice cells={buildShapes['enclosure:'+n]||[]} active={selectedBuildKind==='enclosure'&&selectedBuildSize===n} disabled={busy||n>(r?.remaining||0)} onclick={()=>selectBuilding('enclosure',n)}/>{/each}{#each ['kiosk','pavilion','petting_zoo',...(s.ruleset==='marine'?['small_aquarium','large_aquarium']:[]),...(r?.upgraded?['reptile_house','large_bird_aviary']:[])].filter(kind=>buildingAvailable(kind,(buildShapes[kind]||[]).length)) as kind (kind)}<BuildingChoice {kind} cells={buildShapes[kind]||[{q:0,r:0}]} active={selectedBuildKind===kind} disabled={busy} onclick={()=>selectBuilding(kind)}/>{/each}</div>
   {#if placement&&(pending?.kind!=='buildNext'||selectedBuildAvailable)}<PlacementControls cells={placement.cells} kind={placement.kind} caption={placement.caption} rotation={buildRotation} flip={buildFlip} allowFlip={placement.allowFlip} disabled={busy} placed={!!cells.length} onrotate={()=>buildRotation=(buildRotation+1)%6} onflip={()=>buildFlip=!buildFlip}/>{/if}
   
   <p>{t($locale,`强度 ${r?.power} · 剩余 ${r?.remaining}`,`Strength ${r?.power} · Remaining ${r?.remaining}`)}</p>
   {#if exercise?.suggestedCells}<button disabled={busy} on:click={()=>{buildAnchor=null;cells=[...exercise!.suggestedCells!]}}>{t($locale,'选择本题目标格','Use Suggested Hexes')}</button>{/if}
   {#if exercise?.suggestedExtraCells&&(r?.played||0)>0&&r?.variant!==1&&r?.variant!==2}<button disabled={busy} on:click={()=>{buildAnchor=null;cells=[...exercise!.suggestedExtraCells!]}}>{t($locale,'选择下一栋目标格','Use Next Suggested')}</button>{/if}
   {#if r?.variant===3}<p>{t($locale,`建造3：预算为强度+1；${r.upgraded?'标准饲养区可重复尺寸，其他建筑仍有限制。':'I面只建一栋。'}`,`Build 3: budget is strength +1; ${r.upgraded?'standard enclosure sizes may repeat.':'Side I builds 1 structure.'}`)}</p>{:else if r?.variant===4}<p>{t($locale,`建造4：${p.played.includes('219')?'地质学家允许覆盖多格水岩；':'已用水岩额度 '+(r.terrainCovered||0)+'/1；'}${r.upgraded?'本次执行首次覆盖水岩领取2钱，与工程师共享额度。':p.played.includes('219')?'不收覆盖附加费。':'覆盖额外支付2钱。'}`,`Build 4: ${p.played.includes('219')?'Diversity Researcher allows covering multiple water/rock; ':'terrain cover used '+(r.terrainCovered||0)+'/1; '}${r.upgraded?'gain 2 money on first water/rock cover.':'+2 money surcharge on water/rock.'}`)}</p>{/if}
   <p>{t($locale,`已选 ${cells.length} 格`,`Selected ${cells.length} hex(es)`)}</p>
   {#if selectedBuildAvailable&&buildingAvailable(selectedBuildKind,currentBuildShape.length)}<button class="primary normal-build" disabled={busy||!cells.length||cells.length>(r?.remaining||0)||((r?.played||0)>0&&!r?.upgraded)} on:click={()=>send({kind:'choice',buildings:[{kind:selectedBuildKind,cells}]})}>{selectedBuildKind==='enclosure'?t($locale,'建造所选饲养区','Build Enclosure'):t($locale,'建造所选'+label(selectedBuildKind),'Build '+labelL(selectedBuildKind,'en'))}</button>{/if}
   {#if (r?.variant===1||r?.variant===2)&&buildingAvailable(r.variant===1?'pavilion':'kiosk',1,true)}
    {@const extraKind=r.variant===1?'pavilion':'kiosk'}
    <div class="marine-extra-build" class:used={r.extraBuildingDone}>
     <div class="extra-building-badge"><GameIcon kind={extraKind} size={42}/><span>{t($locale,'额外'+label(extraKind),'Extra '+labelL(extraKind,'en'))}<small>{r.extraBuildingDone?t($locale,'本次已建造','Built this action'):t($locale,'每次限 1 座 · 不占强度','Max 1 · Free strength')}</small></span><b><GameIcon kind="money" size={24}/>{r.upgraded?2:3}</b></div>
     <p>{t($locale,`可在常规建筑之前、之间或之后建造；不占常规同种额度。${r.variant===2?'贩售亭彼此至少相距3格。':'休憩亭照常给1魅力。'}`,`May be built before, between, or after normal builds. ${r.variant===2?'Kiosks must be >=3 spaces apart.':'Pavilion grants +1 Appeal.'}`)}</p>
     <div class="extra-building-controls">
      <button disabled={busy||r.extraBuildingDone} on:click={()=>{buildingKind=extraKind;buildAnchor=null;cells=[]}}>{t($locale,'选择额外亭种类 · 点地图','Select Extra Building')}</button>
      {#if exercise?.suggestedExtraCells}<button disabled={busy||r.extraBuildingDone} on:click={()=>{buildingKind=extraKind;buildAnchor=null;cells=[...exercise!.suggestedExtraCells!]}}>{t($locale,'选择额外亭子位置','Use Suggested Space')}</button>{/if}
      <button class="primary" disabled={busy||r.extraBuildingDone||cells.length!==1||p.money<(r.upgraded?2:3)} on:click={()=>send({kind:'choice',choice:'extraBuilding',buildings:[{kind:extraKind,cells}]})}>{t($locale,`建造额外${label(extraKind)} · ${r.upgraded?2:3}钱`,`Build Extra ${labelL(extraKind,'en')} (${r.upgraded?2:3} Money)`)}</button>
     </div>
     {#if r.extraBuildingDone&&r.played===0}<small>{t($locale,'已完成额外亭建造，可继续常规建造或结束行动。','Extra building placed; continue normal build or finish.')}</small>{/if}
    </div>
   {/if}
   {#if (r?.played||0)>0||r?.extraBuildingDone}<button disabled={busy} on:click={()=>send({kind:'choice',choice:'finish'})}>{t($locale,'结束建造','Finish Build')}</button>{/if}
   {:else if pending?.kind==='returnWorker'}<p>{trServer(pending.reason,$locale)}</p>{#each ['reputation','partner','university','project'] as task}{#if (p.associationWorkers?.[task]||0)>0}<button disabled={busy} on:click={()=>send({kind:'choice',target:task})}>{t($locale,`从${label(task)}收回 1 名协会事务员`,`Return 1 Worker from ${labelL(task,'en')}`)}</button>{/if}{/each}<button disabled={busy} on:click={()=>send({kind:'choice',choice:'skip'})}>{t($locale,'跳过加班','Skip Extra Shift')}</button>
   {:else if pending?.kind==='associationNext'}<div class="association-dock"><div class="association-work">{#if r?.variant===2&&!r.upgraded&&!associationUnavailable('hire')}<button class="hire-worker-choice" disabled={associationUnavailable('hire')} on:click={()=>doAssociationTask('hire')}><GameIcon kind="worker" size={30}/>{t($locale,'雇用协会事务员','Hire Association Worker')}<small>{t($locale,'替代保护项目 · 新人留在任务格','Replaces Conservation Project')}</small></button>{/if}{#if r?.variant===2&&r.upgraded}<div class="association-extra-workers" role="group" aria-label={t($locale,'协会2额外派工','Assoc 2 Extra Workers')}><span><GameIcon kind="worker" size={24}/>{t($locale,'本项额外派工','Extra Workers')}</span>{#each [0,1,2,3].filter(n=>n<p.available) as n (n)}<button class:chosen={associationExtraWorkers===n} aria-pressed={associationExtraWorkers===n} aria-label={t($locale,'额外派出 '+n+' 名协会事务员',`Send ${n} extra worker(s)`)} disabled={busy||n>=p.available} on:click={()=>associationExtraWorkers=n}>{t($locale,`${n}人 · 需求−${n*2}`,`+${n} · -${n*2} Str`)}</button>{/each}<small>{t($locale,'每次任务独立选择；所需正常人数另计。','Chosen per task in addition to normal workers.')}</small></div>{/if}{#if r?.variant===1}<p class="supply-explanation">{t($locale,`协会1：合作动物园${r.upgraded?'和大学':''}任务从板外供应取得，可以重复；板上那一枚保留。免费奖励仍按普通规则。${r.upgraded?'动物类大学直接取具体板块，不消耗通用指示牌。':''}`,`Assoc 1: Partner Zoo${r.upgraded?' & University':''} tasks take from off-board supply and may repeat.`)}</p>{/if}
   <AssociationChoices bind:panel={associationPanel} projectAvailable={!associationUnavailable('project')&&(s.associationProjectOptions===undefined||Object.values(s.associationProjectOptions).some(tiers=>tiers.length))} disabled={busy||replaying} strengthReduction={r?.variant===2&&r.upgraded?2*associationExtraWorkers:0} partners={s.partnerOptions||[]} universities={s.universityOptions||[]} unavailable={taskUnavailable} ontask={doAssociationTask}/>
   {#if r?.variant===4&&!r.upgraded&&r.played===0&&r.power>=5}<div class="association-alternative"><p>{t($locale,'协会4 I：强度至少5时，可放弃本次全部派工，先滑动协会卡，再执行一次额外行动。此选择不需要空闲协会事务员。','Assoc 4 (I): at strength >=5, skip worker tasks to gain Determination (slide card then take an extra action).')}</p><button class="primary" disabled={busy||r.power<5} on:click={()=>send({kind:'choice',choice:'determination'})}><GameIcon kind="after_action" size={22}/>{t($locale,'改用果断 · 先滑动再行动','Use Determination')}</button>{#if p.multipliers?.association}<small>{t($locale,'双重各次独立选择；整组滑动后依次执行果断。','Chosen independently per multiplier copy.')}</small>{/if}</div>{/if}{#if associationPanel==='project'}<div class="association-project-options"><div class="project-buttons" aria-label={t($locale,'支持保护项目','Support Conservation Project')}>{#each hand.filter(c=>(c.kind==='project'||c.kind==='baseProject')&&projectAvailable(c.id)) as card}<ProjectStrip {card} visibleTiers={s.associationProjectOptions?.[card.id]??null} occupied={[-1,-1,-1]} unavailable={associationUnavailable('project')} onchoose={i=>supportProject(card.id,i)} onselect={()=>detail=card}/>{/each}{#each s.projects as q}{#if find(q.id)&&projectAvailable(q.id)}<ProjectStrip card={find(q.id)!} visibleTiers={s.associationProjectOptions?.[q.id]??null} occupied={q.occupied} unavailable={associationUnavailable('project')} onchoose={i=>supportProject(q.id,i)} onselect={()=>detail=find(q.id)||null}/>{/if}{/each}{#if r?.upgraded}{#each s.display as id,i}{#if find(id)?.kind==='project'&&projectAvailable(id)}<ProjectStrip card={find(id)!} sourceLabel={t($locale,`展示${i+1}槽 · 付${i+1}钱币`,`Slot ${i+1} · Pay ${i+1}`)} visibleTiers={s.associationProjectOptions?.[id]??null} occupied={[-1,-1,-1]} unavailable={associationUnavailable('project')||!inReputationRange(i)||p.money<i+1} onchoose={tier=>supportProject(id,tier)} onselect={()=>detail=find(id)||null}/>{/if}{/each}{/if}</div>{#if releaseCandidates.length}<div class="release-animals"><span>{t($locale,'放归项目：选择上方动物或下方园内卡牌','Release Project: choose an Animal below')}</span><CardChoices cards={releaseCandidates.map(card=>({card,caption:t($locale,'放归动物','Release'),disabled:busy}))} selected={releaseAnimal} title={t($locale,'选择放归动物','Select Animal to Release')} onselect={pickPlayed}/>{#if releaseCandidates.some(c=>c.id===releaseAnimal)}<AnimalSourceChoice animal={find(releaseAnimal)||null} player={p} board={s.board} map={currentMap} disabled={busy||replaying} bind:value={releaseSource}/>{/if}</div>{/if}{#each ['215','218'] as id}{#if baseProjectBonusAvailable&&(p.cardTokens?.[id]||0)>0&&p.played.includes(id)}<label class="token-check"><input type="checkbox" bind:group={spendCardTokens} value={id}/><span>{cardNameL(find(id),$locale)||id} · {t($locale,`花1枚标记（仅基础项目，剩 ${p.cardTokens?.[id]}）`,`Spend 1 Token (Base project only, ${p.cardTokens?.[id]} left)`)}</span></label>{/if}{/each}</div>{/if}</div><div class="association-finish">{#if (r?.played||0)>0}{#if r?.upgraded}<div class="association-terminal"><p>{t($locale,'完成全部任务后，选择最后一步；执行后不能返回本次派工。','Final step after tasks (cannot resume tasks afterward):')}</p><!-- Donate is a final action only when it can be paid. -->{#if p.donationCost>=0&&p.money>=p.donationCost}<button disabled={busy} on:click={()=>send({kind:'choice',choice:'donate'})}><GameIcon kind="conservation" size={22}/>{t($locale,`捐赠 ${p.donationCost} 钱 · 保护点数 +1`,`Donate ${p.donationCost} Money -> +1 CP`)}</button>{/if}{#if r.variant===4}<button class="primary" disabled={busy} on:click={()=>send({kind:'choice',choice:'takeCard'})}><GameIcon kind="cards" size={22}/>{t($locale,'免费取牌 · 代替捐赠','Free Card (Replaces Donate)')}</button>{/if}</div>{/if}<button disabled={busy} on:click={()=>send({kind:'choice',choice:'finish'})}>{t($locale,'结束协会行动','Finish Association')}</button>{/if}</div></div>
   {:else if pending?.kind==='sponsorNext'}{#if r?.sponsorDiscountAvailable}<div class="sponsor-coupon"><button class:chosen={useSponsorDiscount} aria-pressed={useSponsorDiscount} disabled={busy} on:click={()=>useSponsorDiscount=!useSponsorDiscount}><GameIcon kind="sponsors" size={24}/>{useSponsorDiscount?t($locale,'本张使用等级−2','Applying Level -2'):t($locale,'本张使用等级−2（可选）','Apply Level -2 (Optional)')}</button><small>{selected&&useSponsorDiscount?t($locale,`本张等级 ${sponsorPrice(selected)} → ${Math.max(0,sponsorPrice(selected)-2)}`,`Level ${sponsorPrice(selected)} -> ${Math.max(0,sponsorPrice(selected)-2)}`):t($locale,'剩余 1 次','1 left')}</small></div>{/if}<p>{t($locale,'剩余等级 ','Remaining Level ')}{r?.remaining}</p><CardChoices cards={cardOptions('sponsor',s,r,busy)} {selected} disabled={busy} title={t($locale,'本次赞助商','Play Sponsor')} onselect={pickCard}/>{#if selected&&s.display.includes(selected)}<div class="animal-source-readout"><GameIcon kind="money" size={25}/><span>{t($locale,`先支付 ${s.display.indexOf(selected)+1} 钱币`,`Pay ${s.display.indexOf(selected)+1} Money slot cost`)}<small>{t($locale,`公共第${s.display.indexOf(selected)+1}槽 · 声望范围照常`,`Display Slot ${s.display.indexOf(selected)+1} · within Rep range`)}</small></span></div>{/if}{#if r?.variant===2}<div class="sponsor-bonus-status"><GameIcon kind="money" size={26}/><span>{t($locale,`赞助商2 · 首次实际收入 +${r.upgraded?5:3}`,`Sponsors 2 · First Money Gain +${r.upgraded?5:3}`)}<small>{r.sponsorMoneyBonusUsed?t($locale,'本次加成已领取，后续收入照常','Bonus already claimed this action'):t($locale,'当前加成尚未领取 · 0收入不触发','Ready · triggers on first positive gain')}</small></span></div>{/if}{#if (find(selected)?.facts as any)?.uniqueBuilding?.present}<p>{t($locale,`此牌必须放置独有建筑，已选 ${cells.length} 格。只可旋转，不能镜像。`,`Must place unique building (${cells.length} hex selected; rotate only, no flip).`)}</p>{#if exercise?.suggestedCells}<button disabled={busy} on:click={()=>cells=[...exercise!.suggestedCells!]}>{t($locale,'选择本题建筑位置','Use Suggested Space')}</button>{/if}{/if}<button class="primary" disabled={busy||!selected||!!sponsorBuilding?.present&&cells.length!==placement?.cells.length||(s.display.includes(selected)&&(!r?.upgraded||!inReputationRange(s.display.indexOf(selected))||p.money<s.display.indexOf(selected)+1))} on:click={()=>send({kind:'choice',cards:[selected],cells,...(useSponsorDiscount?{sponsorDiscount:true}:{})})}>{t($locale,'确认打出赞助商','Play Sponsor')}</button>{#if (r?.played||0)>0}<button disabled={busy} on:click={()=>send({kind:'choice',choice:'finish'})}>{t($locale,'结束赞助商行动','Finish Sponsors')}</button>{/if}
   {:else if pending?.kind==='animalNext'||r?.input?.kind==='wazaSmallAnimal'}{#if r?.input?.kind==='wazaSmallAnimal'}<p>{t($locale,'可追加手牌中的1只小型动物，费用、条件和住房照常检查。完成或跳过后，才选择公共小动物。','May play 1 extra Small Animal from hand before taking a display Small Animal.')}</p>{/if}<CardChoices cards={cardOptions('animal',s,r,busy)} {selected} disabled={busy} title={t($locale,'本次动物','Play Animal')} onselect={pickCard}/>
   {#if selected&&s.display.includes(selected)}{@const slotIdx=s.display.indexOf(selected)}{@const baseCost=find(selected)?.liveValues?.cost?.current??Number((find(selected)?.facts as any)?.cost??0)}<div class="animal-source-readout"><GameIcon kind="reputation" size={23}/><span>{t($locale,`公共第${slotIdx+1}槽`,`Display Slot ${slotIdx+1}`)}<small>{t($locale,`槽位费用 +${slotIdx+1}（入园共 ${baseCost+slotIdx+1} 钱）· 当前声望 ${p.reputation}`,`Slot cost +${slotIdx+1} (Total ${baseCost+slotIdx+1} Money) · Rep ${p.reputation}`)}</small></span>{#if s.displayMarks?.[selected]===s.you}<GameIcon kind="money" size={23}/><span>{t($locale,'自有标记','Your Mark')}<small>{t($locale,`付清后 +2钱${r?.variant===4&&r?.upgraded?' · 声望 +1':''}`,`+2 Money${r?.variant===4&&r?.upgraded?' · +1 Rep':''} after play`)}</small></span>{/if}</div>{/if}
   <AnimalModifiers player={p} resolution={r!} requirements={(find(selected)?.facts as any)?.requirements||[]} disabled={busy} bind:waiver={animalWaiver} bind:waiverRequirement={animalWaiverRequirement} bind:camouflage={camouflageSource} bind:camouflageRequirement={ignoredRequirement} bind:extraPayment={animalExtraPayment}/><div class="enclosure-choices" aria-label={t($locale,'安置位置','Select Enclosure')}>{#each housingCandidates as e (e.id)}<BuildingChoice kind={e.kind} cells={e.cells} caption={t($locale,`饲养区 ${e.id} · ${e.cells.length}格`,`#${e.id} · ${e.cells.length} hex`)} active={housingMethod==='enclosure'&&enclosure===e.id} disabled={busy} onclick={()=>chooseEnclosure(e.id)}/>{/each}<small>{housingCandidates.length?'':flockAvailable?t($locale,'当前没有合格的空住房，可使用群集动物。','No empty enclosure; Flock Animal available.'):t($locale,'当前没有满足尺寸、容量及水岩邻接的住房。','No eligible enclosure matches size, capacity & adjacency.')}</small></div>{#if flockAvailable}<button class:chosen={housingMethod==='flock'} aria-pressed={housingMethod==='flock'} disabled={busy} on:click={()=>housingMethod=housingMethod==='flock'?'enclosure':'flock'}>{t($locale,`使用${abilityNames.flock_animal||'群集动物'} · 不占新饲养区`,'Use Flock Animal · Share Enclosure')}</button>{/if}{#if housingMethod!=='flock'&&housingSpecial}<CapacityAllocation options={housingOptions} value={housingAllocation} required={Math.max(0,housingNeed)} disabled={busy||replaying} label={t($locale,'分配入住容量','Allocate Capacity')} onchange={next=>housingAllocation=next}/>{/if}<button class="primary" disabled={busy||!selected||!housingValid||(!!camouflageSource&&!ignoredRequirement)||(animalWaiver&&!animalWaiverRequirement)||(s.display.includes(selected)&&(!r?.upgraded||!inReputationRange(s.display.indexOf(selected))))} on:click={admit}>{t($locale,'确认安置','Play Animal')}</button>{#if r?.input?.kind==='wazaSmallAnimal'}<button disabled={busy} on:click={()=>send({kind:'choice',choice:'skip'})}>{t($locale,'跳过加打，继续公共取牌','Skip Extra Play')}</button>{:else if (r?.played||0)>0}<button disabled={busy} on:click={()=>send({kind:'choice',choice:'finish'})}>{t($locale,'结束出牌','Finish Animals')}</button>{/if}<small>{t($locale,`还可打出 ${r?.input?.kind==='wazaSmallAnimal'?1:r?.remaining} 张`,`${r?.input?.kind==='wazaSmallAnimal'?1:r?.remaining} remaining`)}</small>
   {:else if pending?.kind==='effect'}<p>{t($locale,'以下效果同时触发，你决定顺序：','Simultaneous effects — choose resolution order:')}</p><div class="effect-buttons">{#each effects as e (e.source+':'+e.id)}<button disabled={busy} on:click={()=>send({kind:'choice',choice:e.id})}><small>{effectSourceLabel(e.source)}</small><strong>{effectText(e)}</strong></button>{/each}</div>{#if r?.phase==='main'&&r?.after?.length}<p class="deferred">{t($locale,`⌛ ${r.after.length} 项延后效果已登记，等待完整行动与正常滑动。`,`⌛ ${r.after.length} after-action effect(s) queued.`)}</p>{/if}
   {:else if pending?.kind==='reputationDraw'}<button class="primary" disabled={busy} on:click={()=>send({kind:'choice',choice:'deck'})}>{t($locale,'声望奖励：从牌库抽 1 张','Rep Bonus: Draw 1 from Deck')}</button><p>{t($locale,`也可取前 ${pending.count} 个槽位的一张；取完再继续剩余声望。`,`Or take 1 card from display slots 1–${pending.count}.`)}</p><CardChoices cards={publicTakeOptions} title={t($locale,'声望取牌','Reputation Take')} onselect={takePublic}/>
   {:else if pending?.kind==='effectInput'&&r?.input}
    {@const input=r.input}
    {#if input.kind==='hypnosisTarget'||input.kind==='hypnosisAction'}<HypnosisChoice players={s.players} actor={p} {input} {library} ruleset={s.ruleset} display={s.display} disabled={busy||replaying} bind:boost={extraBoost} {discardBoost} onchoose={send}/>
    {:else if input.kind==='venomRepair'}<div class="venom-repair"><strong>毒液费用不足，需要修订本回合</strong><p>本回合结束时需要支付2钱币，但余额不足。恢复至本回合开始后，请改选能清除自己毒液或取得足够钱币的行动。</p><button class="primary" disabled={busy||replaying} on:click={()=>send({kind:'undo',mode:'venom-restart'})}>修订本回合 · 毒费不足</button><small>暂定训练规则：强制修订可以越过本回合已经揭示的信息；这不代表BGA的已核实处理。当前必须使用此修订入口；其他阶段仍遵守普通撤回限制。</small></div>
    {:else if input.kind==='marineSponsorThree'}<SponsorThreeChoice cards={hand} selected={sponsorDiscard} upgraded={r.upgraded} before={r.sponsorWindow==='before'} moneyMode={r.sponsorMode==='money'} {busy} onselect={selectSponsorDiscard} onchoose={choice=>send({kind:'choice',choice,discard:choice==='skip'?[]:[sponsorDiscard]})}/>{:else if input.kind==='marineSponsorFour'}<div class="sponsor-four-choice"><p><strong>赞助商4 {r.upgraded?'II':'I'} · {r.sponsorWindow==='before'?'行动前':'行动后'}</strong>　{r.upgraded?'弃1张手牌，付有效等级钱币，额外打出1张赞助商手牌。':'弃1张赞助商手牌，精选展示区1张赞助商；不限声望、不付槽位费。'}</p><h3>1 · 选择弃牌</h3><CardChoices cards={hand.filter(c=>r.upgraded||c.kind==='sponsor').map(card=>({card,caption:'作为弃牌',disabled:busy}))} selected={sponsorDiscard} title="赞助商4弃牌" onselect={selectSponsorDiscard}/><h3>2 · {r.upgraded?'选择要打出的赞助商':'选择要精选的展示区赞助商'}</h3><CardChoices cards={r.upgraded?hand.filter(c=>c.kind==='sponsor'&&c.id!==sponsorDiscard).map(card=>({card,caption:'支付 '+sponsorPrice(card.id)+' 钱币',disabled:busy||p.money<sponsorPrice(card.id)})):publicTakeOptions.filter(c=>c.card.kind==='sponsor')} {selected} title="赞助商4目标" emptyMessage={r.upgraded?'没有其他赞助商手牌，本次可跳过。':'展示区没有赞助商，可只弃牌或跳过。'} onselect={selectCard}/>{#if r.upgraded&&(find(selected)?.facts as any)?.uniqueBuilding?.present}<p>点击地图安置独有建筑；已选 {cells.length} 格。</p>{/if}<div class="sponsor-four-confirm">{#if !r.upgraded&&!s.display.some(id=>find(id)?.kind==='sponsor')}<button class="discard-only" disabled={busy||!sponsorDiscard} on:click={()=>send({kind:'choice',discard:[sponsorDiscard]})}>只弃置所选赞助商</button>{/if}<button class="primary" disabled={busy||!sponsorDiscard||!selected||!!sponsorBuilding?.present&&cells.length!==placement?.cells.length||sponsorDiscard===selected||(r.upgraded?(!p.hand.includes(selected)||p.money<sponsorPrice(selected)):!s.display.includes(selected))} on:click={()=>send({kind:'choice',discard:[sponsorDiscard],...(r.upgraded?{cards:[selected],cells}:{slots:[s.display.indexOf(selected)]})})}>{r.upgraded?'弃牌并付 '+sponsorPrice(selected)+' 钱币打出':'弃牌并精选展示区赞助商'}</button><button disabled={busy} on:click={()=>{sponsorDiscard='';selected='';cells=[]}}>重新选择</button><button disabled={busy} on:click={()=>send({kind:'choice',choice:'skip'})}>{r.sponsorWindow==='before'?'保留到行动后':'放弃本次额外效果'}</button></div><small>{r.upgraded?(r.sponsorWindow==='before'?'主行动收入尚未领取；可保留到领钱之后再付款。':'主行动收入已领取；完成本次打牌后再结束行动。'):'也可直接点下方手牌选择弃牌，再点展示区选择目标。'}</small></div>
    {:else if input.kind==='cardsMode'}<div class="cards-after-digging"><button class="primary" disabled={busy} on:click={()=>send({kind:'choice',mode:'draw'})}><GameIcon kind="cards" size={25}/>{t($locale,`${r.upgraded?'开始逐张取':'取'} ${(r.upgraded?[0,1,2,2,3,4]:[0,1,1,2,2,3])[Math.min(5,r.power)]} 张牌${(r.upgraded?[0,0,1,0,1,1]:[0,1,0,1,0,1])[Math.min(5,r.power)]?'，再弃 1 张':''}`,`Draw ${(r.upgraded?[0,1,2,2,3,4]:[0,1,1,2,2,3])[Math.min(5,r.power)]}${(r.upgraded?[0,0,1,0,1,1]:[0,1,0,1,0,1])[Math.min(5,r.power)]?', Discard 1':''}`)}</button>{#if r.power>=(r.upgraded?3:5)}<CardChoices cards={publicTakeOptions} title={t($locale,'或精选 1 张 · 不限声望','Or Snap 1 Display Card')} onselect={takePublic}/><small>{t($locale,'也可直接点击展示区卡牌。','Or click a display card directly.')}</small>{/if}</div>
    {:else if input.kind==='cardsDraw'} <div class="sequential-draw"><div class="draw-progress"><GameIcon kind="cards" size={38}/><strong>{t($locale,`取第 ${r.played+1} 张`,`Card ${r.played+1}`)}<small>{t($locale,`本次共 ${r.played+input.count} 张 · 还可取 ${input.count} 张`,`Total ${r.played+input.count} · ${input.count} left`)}</small></strong></div><p>{t($locale,'每取一张后再决定下一张来源；展示区空位本回合内不补、不左移。','Choose deck or display for each card; empty display slots refill at end of turn.')}</p><button class="primary draw-deck" disabled={busy||s.deckCount+s.discardCount===0} on:click={()=>send({kind:'choice',choice:'deck'})}><GameIcon kind="cards" size={32}/><span>{t($locale,'从牌库抽 1 张','Draw 1 from Deck')}<small>{t($locale,'看到新牌后，不能撤回到抽牌之前','Cannot undo past seeing a deck card')}</small></span></button>{#if input.count>1}<button class="draw-deck draw-remaining" disabled={busy||s.deckCount+s.discardCount===0} on:click={()=>send({kind:'choice',choice:'deckRemaining'})}><GameIcon kind="cards" size={24}/><span>{t($locale,'剩余全部从牌库摸取','Draw All Remaining from Deck')}<small>{t($locale,`剩余 ${input.count} 张`,`${input.count} remaining`)}</small></span></button>{/if}<CardChoices cards={publicTakeOptions} title={t($locale,'或取声望范围内的展示区卡牌','Or Take Display Card in Rep Range')} onselect={takePublic}/><small>{t($locale,`也可直接点下方展示区。${r.cardsDiscard?'全部取完后，再选择弃 1 张。':'本次无需弃牌。'}`,`Or click display below. ${r.cardsDiscard?'Discard 1 after drawing all.':'No discard required.'}`)}</small></div>
    {:else if input.kind==='animalReputation'}<div class="animal-reputation-choice"><GameIcon kind="reputation" size={40}/><div><strong>{t($locale,'动物 II · 开始奖励','Animals II · Start Bonus')}</strong><p>{t($locale,'强度至少 5，可先获得 1 声望，也可放弃。声望及途经奖励结清后，再选择动物。','At strength >=5, you may gain +1 Reputation before playing animals.')}</p></div><button class="primary" disabled={busy} on:click={()=>send({kind:'choice',choice:'gain'})}>{t($locale,'获得 1 声望','Gain 1 Reputation')}</button><button disabled={busy} on:click={()=>send({kind:'choice',choice:'skip'})}>{t($locale,'放弃声望，继续选动物','Skip Reputation')}</button><small>{t($locale,'本次仍须合法打出至少 1 只动物，不能只领声望就结束。','You must still legally play at least 1 Animal.')}</small></div>
    {:else if input.kind==='marineSponsorExchange'}<SponsorExchange before={r.sponsorWindow==='before'} upgraded={r.upgraded} money={p.money} x={p.x} disabled={busy} onexchange={choice=>send({kind:'choice',choice})}/>{:else if input.kind==='universitySearch'}<p>{t($locale,`可从牌库逐张公开，首张持有${label(input.cards?.[0]||'')}图标的动物或赞助商入手，其余保持顺序放回牌库底。不是从展示区选牌，冲浪不触发。`,`Reveal cards from deck until first Animal/Sponsor with ${labelL(input.cards?.[0]||'','en')} icon (added to hand).`)}</p><button class="primary" disabled={busy} on:click={()=>send({kind:'choice',choice:'search'})}>{t($locale,'搜索首张匹配图标牌','Search Matching Card')}</button><button disabled={busy} on:click={()=>send({kind:'choice',choice:'skip'})}>{t($locale,'不搜牌，保留大学','Skip Search')}</button>
{:else if input.kind==='pilferTarget'}<p>只能在当前并列最高且未受隔离实验室保护的玩家中选择。可选择自己，届时本次没有转移。</p>{#each input.cards||[] as seat}<button disabled={busy} on:click={()=>send({kind:'choice',choice:seat})}>选择第 {Number(seat)+1} 席{Number(seat)===s.you?'（自己）':''}</button>{/each}
{:else if input.kind==='pilferPayment'}<p>由你决定支付方式。选择手牌后由服务器随机抽取，不能自行指定；终局计分卡牌不参与。</p>{#if input.cards?.includes('money')}<button class="primary" disabled={busy} on:click={()=>send({kind:'choice',choice:'money'})}>支付 5 钱币给第 {input.count+1} 席</button>{/if}{#if input.cards?.includes('card')}<button disabled={busy} on:click={()=>send({kind:'choice',choice:'card'})}>随机交出 1 张动物园手牌</button>{/if}
{:else if input.kind==='extraAction'}<p>正常滑动已完成。读取自己所选行动卡的当前强度与升级面；额外行动仍在同一回合内。</p><BoostControl value={extraBoost} max={p.x} disabled={busy||replaying} label="额外行动X增强" onchange={value=>extraBoost=value}/><div class="extra-action-buttons">{#each p.actions as a,i}{#if !(input.cards||[]).some(k=>k.startsWith('only:'))||(input.cards||[]).includes('only:'+a.kind)}<ActionChoice card={actionReference(library,a.kind,a.variant,s.ruleset)} kind={a.kind} upgraded={a.upgraded} caption={'追加 · 强度'+((p.actionStrengths?.[i]??i+1)+Number(extraBoost)+(discardBoost?1:0))} ariaLabel={'追加'+label(a.kind)+' · 强度'+((p.actionStrengths?.[i]??i+1)+Number(extraBoost)+(discardBoost?1:0))+' · '+(a.upgraded?'II':'I')} disabled={busy} onclick={()=>send({kind:'choice',action:a.kind,discardBoost,boost:Number(extraBoost)})}/>{#if a.kind==='sponsors'}<button disabled={busy} on:click={()=>send({kind:'choice',action:'sponsors',mode:'money',discardBoost,boost:Number(extraBoost)})}>追加赞助商收入</button>{/if}{/if}{/each}</div>{#if !(input.cards||[]).some(k=>k.startsWith('only:'))}<div class="extra-action-buttons extra-x-actions" role="group" aria-label="额外行动改取X">{#each p.actions as a,i}<ActionChoice card={actionReference(library,a.kind,a.variant,s.ruleset)} kind={a.kind} upgraded={a.upgraded} caption={i===0?'取X · 不移位':'取X · 移至1'} ariaLabel={'额外取1X · '+label(a.kind)} disabled={busy||p.x>=5} onclick={()=>send({kind:'choice',action:a.kind,mode:'x'})}/>{/each}</div>{/if}{#if input.cards?.includes('skip')}<button disabled={busy} on:click={()=>send({kind:'choice',choice:'skip'})}>跳过额外行动</button>{/if}
{#if !(input.cards||[]).some(k=>k.startsWith('only:'))||(input.cards||[]).includes('only:cards')}{@const a=p.actions.find(a=>a.kind==='cards')}{@const i=p.actions.findIndex(a=>a.kind==='cards')}{#if a}<SnapChoice {library} display={s.display} variant={a.variant||0} upgraded={a.upgraded} power={(p.actionStrengths?.[i]??i+1)+Number(extraBoost)+(discardBoost?1:0)} disabled={busy} title="额外行动精选" onchoose={slots=>send({kind:'choice',action:'cards',mode:'snap',slots,discardBoost,boost:Number(extraBoost)})}/>{/if}{/if}
{:else if input.kind==='expedition'}<p>每次新增海洋图标独立选择一次。弃的是园内人物，既有收益保留；也可以直接蛙潜，不需要先弃人物。</p>{#if (input.cards||[]).length}<CardChoices cards={referencedCards(input.cards||[]).map(card=>({card,caption:'弃人物 · 保护点数 +1',disabled:busy}))} title="远征弃人物" onselect={id=>send({kind:'choice',choice:'discard',cards:[id]})}/>{/if}<button class="primary" disabled={busy} on:click={()=>send({kind:'choice',choice:'diving'})}>远征蛙潜 · 公开3张找赞助商</button><button disabled={busy} on:click={()=>send({kind:'choice',choice:'skip'})}>跳过本次远征</button>{:else if input.kind==='wazaSmallDisplay'}<p>可取任意槽位的1张小型动物，不受声望限制。不会再追加出牌机会，空位在回合末补充。</p><CardChoices cards={referencedCards(input.cards||[]).map(card=>({card,caption:'领取此小动物',disabled:busy}))} title="领取小型动物" onselect={id=>send({kind:'choice',cards:[id]})}/><button disabled={busy} on:click={()=>send({kind:'choice',choice:'skip'})}>跳过公共取牌</button>{:else if input.kind==='symbiosis'}<p>复制一项普通能力；也可点下方园内动物。不会重复获得印刷分数、图标或珊瑚收益。</p><CopyAbilityChoice cards={p.played.map(find).filter((c):c is ReferenceCard=>!!c)} options={input.cards||[]} {selected} {peaceful} disabled={busy||replaying} onchoose={key=>send({kind:'choice',choice:key})}/><small class="copy-chain-help">共生链保留最初发动者；复制育儿袋时，牌垫在发动者下面。已使用的共生不会再次进入同一条复制链。</small>
{:else if input.kind==='scavenging'}<p>食腐 · 查看候选牌后选择保留 1 张</p>
{:else if input.kind==='scubaDive'}<p>蛙潜已公开翻牌，选其中1张赞助商入手，其余弃掉。此处翻出的冲浪不生效。</p><CardChoices fullCard={true} cards={referencedCards(input.cards||[]).map(card=>({card,caption:'保留此赞助商',disabled:busy}))} title="蛙潜赞助商" onselect={id=>send({kind:'choice',cards:[id]})}/>
    {:else if input.kind==='glide'}<p>可弃至多 {input.count} 张手牌。按海洋图标总数逐个奖励：双图标计2，非海洋牌可弃但不给奖励。</p><CardChoices cards={hand.map(card=>({card,caption:picks.includes(card.id)?'已选弃置':'滑翔弃牌',disabled:busy}))} selected={picks} title="选择滑翔弃牌" onselect={toggleTarget}/><button class="primary" disabled={busy||picks.length>input.count} on:click={()=>send({kind:'choice',cards:picks})}>确认滑翔弃牌（{picks.length}张）</button><button disabled={busy} on:click={()=>send({kind:'choice',cards:[]})}>跳过滑翔弃牌</button>
    {:else if input.kind==='glideReward'}<p>为本次海洋图标选1份奖励。同次滑翔可以重复选择相同奖励；建亭仍须符合一般放置规则。</p><button disabled={busy} on:click={()=>send({kind:'choice',choice:'reputation'})}>滑翔获得 1 声望</button><button disabled={busy} on:click={()=>send({kind:'choice',choice:'appeal'})}>滑翔获得 2 魅力</button><button disabled={busy} on:click={()=>send({kind:'choice',choice:'kiosk'})}>滑翔免费建贩售亭</button>
    {:else if input.kind==='migration'}<p>迁入新建{label(migrationDestination?.kind||'')}（{migrationDestination?.id}号）。选择上方动物或下方园内卡牌，不再次领取入场收益；迁移完成后也可结束。</p><CardChoices cards={migrationCandidates.map(card=>({card,caption:'迁入本次新馆',disabled:busy}))} {selected} title="选择迁移动物" emptyMessage="没有尚可迁入此类新馆的动物，可以结束迁移。" onselect={pickPlayed}/>{#if migrationCandidates.some(c=>c.id===selected)}<div class="migration-housing"><AnimalSourceChoice animal={find(selected)||null} player={p} board={s.board} map={currentMap} exclude={migrationDestination?.id||0} disabled={busy||replaying} bind:value={migrationSource}/><div class="migration-destination"><CapacityAllocation options={migrationOptions} value={migrationAllocation} required={Math.max(0,migrationNeed)} disabled={busy||replaying} label="分配迁入容量" onchange={next=>migrationAllocation=next}/><small>本次分配须包含刚建成的新馆。</small></div></div>{/if}<button class="primary" disabled={busy||!migrationCandidates.some(c=>c.id===selected)||!migrationSource.ready||!migrationHousingValid} on:click={()=>send({kind:'choice',cards:[selected],allocation:migrationAllocation,...sourceCommand(migrationSource)})}>迁入本次新馆</button><button disabled={busy} on:click={()=>send({kind:'choice',choice:'finish'})}>结束本次迁移</button>
    {:else if input.kind==='continentReward'} <p>可以保留标记，或移除本次合格洲区标记并领取以下一种奖励。移除最后一个标记还获得1保护点数。</p><div class="continent-choices" aria-label="选择领奖洲区">{#each input.cards||[] as tag}<button class="continent-choice" class:chosen={continentTarget===tag} aria-pressed={continentTarget===tag} disabled={busy} on:click={()=>continentTarget=tag}><GameIcon kind={tag} size={30}/><b>{label(tag)}</b></button>{/each}</div><div class="continent-rewards">{#each [['reputation_1','获得 1 声望'],['money_4','获得 4 钱币'],['appeal_2','获得 2 魅力'],['clever_1','机灵 1 · 行动后移动'],['free_kiosk_or_pavilion','免费建造贩售亭或休憩亭']] as option}<button disabled={busy} on:click={()=>{if(r?.input?.cards?.includes(continentTarget))send({kind:'choice',target:continentTarget,choice:option[0]})}}>{option[1]}</button>{/each}</div><button disabled={busy} on:click={()=>send({kind:'choice',choice:'skip'})}>保留洲区标记</button>
    {:else if input.kind==='rescueAnimal'}<p>刨挖已经完成。此动物可放入空救护槽：只保留牌首动物信息和图标，触发其他卡的相应效果；不支付动物费用，也不结算它自身的分数、条件或能力。</p><CardChoices fullCard={true} cards={referencedCards(input.cards||[]).map(card=>({card,caption:'救护至救助站',disabled:busy}))} title="救护动物" onselect={id=>send({kind:'choice',choice:id})}/><button disabled={busy} on:click={()=>send({kind:'choice',choice:'skip'})}>不救护，留在弃牌堆</button>
    {:else if input.kind==='engineerCopy'}<p>选择本次建造过的建筑，再点地图定位。复制照常每格付2钱，不占强度。</p><div class="building-supply">{#each buildTargets as target (target.target)}<BuildingChoice kind={target.kind} cells={target.cells} active={bonusTarget?.target===target.target} disabled={busy} onclick={()=>bonusBuildTarget=target.target}/>{/each}</div>{#if exercise?.suggestedExtraCells}<button disabled={busy} on:click={()=>{buildAnchor=null;cells=[...exercise!.suggestedExtraCells!]}}>选择本题复制位置</button>{/if}<button class="primary" disabled={busy||!bonusTarget||cells.length!==bonusTarget.cells.length} on:click={()=>send({kind:'choice',target:bonusTarget?.target,cells})}>付费复制所选建筑</button><button disabled={busy} on:click={()=>send({kind:'choice',choice:'skip'})}>跳过额外复制</button>
    {:else if input.kind==='reconstruction'}<ReconstructionChoice bind:this={reconstructionPlanner} enclosures={p.enclosures} {busy} onsubmit={send} onpreview={value=>reconstructionPreview=value}/>{:else if input.kind==='expandEnclosure'}<p>点击上方饲养区或地图实体，再选择一个新增格；保留全部旧格，免费扩大为下一尺寸的合法形状。</p><EnclosureChoices buildings={enclosureCandidates} selected={enclosure} mode="expand" disabled={busy||replaying} onselect={chooseEnclosure}/>{#if exercise?.suggestedCells}<button disabled={busy} on:click={()=>cells=[...exercise!.suggestedCells!]}>选择本题新增格</button>{/if}<p>新增格：{cells.map(c=>c.q+','+c.r).join(' · ')||'移到地图预览，点击固定位置'}</p><button class="primary" disabled={busy||!chosenEnclosure||cells.length!==1} on:click={()=>send({kind:'choice',enclosures:[Number(enclosure)],cells})}>确认免费扩大一格</button><button disabled={busy} on:click={()=>send({kind:'choice',choice:'skip'})}>跳过扩建</button>
    {:else if input.kind==='archeologistBonus'}<p>额外领取一个当前未覆盖格的奖励。该格不会被盖住，选择边界奖励也不会再次触发考古学家。</p><div class="map-bonus-choices">{#each input.cards||[] as key}{@const hex=s.board.find(h=>h.q+','+h.r===key)}<button disabled={busy} on:click={()=>send({kind:'choice',choice:key})}>复制 {label(hex?.bonus||'')} · {key}</button>{/each}</div>
    {:else if input.kind==='sponsorDonation'}<p>本次需要 {p.donationCost} 钱币，获得1保护点数。此牌允许未升级协会时捐赠，仍占用正常公共捐款格。</p><button class="primary" disabled={busy||p.donationCost<0||p.money<p.donationCost} on:click={()=>send({kind:'choice',choice:'donate'})}>支付 {p.donationCost} 钱币并捐赠</button><button disabled={busy} on:click={()=>send({kind:'choice',choice:'skip'})}>跳过捐赠</button>
    {:else if input.kind==='wazaSize'}<p>按牌面体型选择一次。3格动物不属这两类；其他牌的减免不能绕过禁止打出的体型。</p><button class="primary" disabled={busy} on:click={()=>send({kind:'choice',choice:'small'})}>选择小型 · 以后每只吸引+2</button><button disabled={busy} on:click={()=>send({kind:'choice',choice:'large'})}>选择大型 · 以后每只吸引+4</button>{:else if input.kind==='discardPet'}<p>赞助商已入场，可以查看并选择弃牌堆中的一张萌宠牌。</p><CardChoices fullCard={true} cards={referencedCards(input.cards||[]).map(card=>({card,caption:'从弃牌堆取回',disabled:busy}))} title="取回萌宠" onselect={id=>send({kind:'choice',cards:[id]})}/>
    {:else if input.kind==='repeatAction'}<p>{#if r.repeatX}还可再取 {input.count} 次 X；当前持有 {p.x}/5。全部完成后，行动卡移至第1位。{:else}还有 {input.count} 次同类行动可执行，基础强度仍为 {r.power}。本次可单独投入X，全部完成后再滑动。{/if}</p>{#if !r.repeatX}<BoostControl value={repeatBoost} max={p.x} disabled={busy||replaying} label="双重执行X增强" onchange={value=>repeatBoost=value}/>{/if}{#if r.repeatAction==='sponsors'&&!r.repeatX}<div class="repeat-sponsor-mode" role="group" aria-label="双重赞助商方式"><button aria-pressed={repeatMoney} class:chosen={repeatMoney} disabled={busy} on:click={()=>repeatMoney=true}><GameIcon kind="money" size={22}/>获取钱币</button><button aria-pressed={!repeatMoney} class:chosen={!repeatMoney} disabled={busy} on:click={()=>repeatMoney=false}><GameIcon kind="sponsors" size={22}/>打出赞助商</button></div>{/if}<button class="primary" disabled={busy||pyRepeatActionBlocked||(r.repeatX&&p.x>=5)} title={pyRepeatActionBlocked?'当前无可用目标（如可用协会事务员、饲养区、钱币或强度不足），无法再次执行；可先用灰片或点击「放弃剩余次数」':''} on:click={()=>send({kind:'choice',discardBoost:r?.repeatX?'':discardBoost,boost:r?.repeatX?0:Number(repeatBoost),mode:r?.repeatX?'x':r?.repeatAction==='sponsors'&&repeatMoney?'money':''})}>{r.repeatX?'再取 1 X':'执行下一次'+label(r.repeatAction||'')}</button>{#if pyRepeatActionBlocked}<small style="color:#9a3b2c;font-weight:600;margin-left:6px">当前无可执行目标，可先用灰片或点「放弃剩余次数」</small>{/if}<button disabled={busy} on:click={()=>send({kind:'choice',choice:'finish'})}>放弃剩余次数，完成行动</button>
    {#if r.repeatAction==='cards'&&!r.repeatX}{@const a=p.actions.find(a=>a.kind==='cards')}{#if a}<SnapChoice {library} display={s.display} variant={a.variant||0} upgraded={a.upgraded} power={r.power+Number(repeatBoost)+(discardBoost?1:0)} disabled={busy} title="双重行动精选" onchoose={slots=>send({kind:'choice',mode:'snap',slots,discardBoost,boost:Number(repeatBoost)})}/>{/if}{/if}
{:else if input.kind==='attachMultiplier'}{#each p.actions as a}<ActionChoice card={actionReference(library,a.kind,a.variant,s.ruleset)} kind={a.kind} upgraded={a.upgraded} disabled={busy} caption="放置双重" onclick={()=>send({kind:'choice',target:a.kind})}/>{/each}
    {:else if input.kind==='marketing'||input.kind==='tokenSponsor'}{#if input.kind==='tokenSponsor'}<p>霍加狓厩舍剩 {p.cardTokens?.[input.source]||0} 枚标记。本次成功打出才消耗1枚；跳过保留。</p>{/if}<p>从手牌打出一张赞助商，先支付它的有效等级钱币。检查前置条件；不滑动赞助商卡。</p><CardChoices cards={hand.filter(c=>c.kind==='sponsor').map(card=>({card,caption:'手牌 · 支付 '+sponsorPrice(card.id)+' 钱币',disabled:busy}))} {selected} title="选择赞助商" onselect={selectCard}/>{#if (find(selected)?.facts as any)?.uniqueBuilding?.present}<p>请在地图上选择独有建筑的位置；已选 {cells.length} 格。</p>{/if}<button class="primary" disabled={busy||!selected||!!sponsorBuilding?.present&&cells.length!==placement?.cells.length} on:click={()=>send({kind:'choice',cards:[selected],cells})}>支付等级钱币并打出</button><button disabled={busy} on:click={()=>send({kind:'choice',choice:'skip'})}>放弃打出</button>
    {:else if input.kind==='free_university'||input.kind==='free_partner'}<p>只领取协会板图当前可用的板块，不派出协会事务员；图标与地图发展奖励照常结算。</p>{#each input.cards||[] as id}<AssociationTile kind={input.kind==='free_university'?'university':'partner'} target={id} disabled={busy} onclick={()=>send({kind:'choice',choice:id})}/>{/each}
    {:else if input.kind==='sharkAttack'}<p>选择 {input.count} 张声望范围内的展示区动物；也可直接点下方展示区卡牌。合计印刷魅力后除以2向下取整，不执行被弃牌能力。</p><CardChoices cards={publicEffectOptions} selected={picks} title="鲨鱼袭击目标" emptyMessage="没有符合条件的展示区动物。" onselect={pickPublicEffect}/><button class="primary" disabled={busy||picks.length!==input.count} on:click={()=>send({kind:'choice',cards:picks})}>确认鲨鱼袭击</button>
    {:else if input.kind==='mark'}<p>行动已滑动。选择一张未被标记的展示区动物，也可直接点下方展示区卡牌；不限声望范围。</p><CardChoices cards={publicEffectOptions} {selected} title="标记目标" emptyMessage="没有尚未被标记的展示区动物，可以跳过。" onselect={pickPublicEffect}/><button class="primary" disabled={busy||!publicEffectCards.has(selected)} on:click={()=>send({kind:'choice',slots:[s.display.indexOf(selected)]})}>放置标记</button><button disabled={busy} on:click={()=>send({kind:'choice',choice:'skip'})}>跳过标记</button>
    {:else if input.kind==='trade'}<p>本次触发只交换一次。费用须已有，取得的X不能超过5枚。</p><button class="primary" disabled={busy||p.x<1} on:click={()=>send({kind:'choice',choice:'xForMoney'})}>支付 1 X，获得 5 钱币</button><button disabled={busy||p.money<5||p.x>=5} on:click={()=>send({kind:'choice',choice:'moneyForX'})}>支付 5 钱币，获得 1 X</button><button disabled={busy} on:click={()=>send({kind:'choice',choice:'skip'})}>跳过交换</button>
    {:else if input.kind==='digging'||input.kind==='rescueDigging'}<DiggingChoice count={input.count} display={s.display.map(find)} {hand} disabled={busy||replaying} onchoose={digCard} onskip={()=>send({kind:'choice',choice:'skip'})}/>
    {:else if input.kind==='sawing'}<p>选择上方空标准饲养区或地图实体，确认后移除，每格获得2钱币；其余建筑可以断开。</p><EnclosureChoices buildings={enclosureCandidates} selected={enclosure} mode="saw" disabled={busy||replaying} onselect={chooseEnclosure}/><button class="primary" disabled={busy||!chosenEnclosure} on:click={()=>send({kind:'choice',enclosures:[Number(enclosure)]})}>确认削减空饲养区</button><button disabled={busy} on:click={()=>send({kind:'choice',choice:'skip'})}>跳过削减</button>
    {:else if input.kind==='storeCard'}<p>选择上方卡牌或直接点手牌，确认后放入洞穴；存入时不领取钱币。</p><CardChoices cards={hand.map(card=>({card,caption:'存入洞穴',disabled:busy}))} {selected} title="选择储藏手牌" emptyMessage="没有可储藏的手牌。" onselect={selectCard}/><button class="primary" disabled={busy||!p.hand.includes(selected)} on:click={()=>send({kind:'choice',cards:[selected]})}>存入洞穴</button><button disabled={busy} on:click={()=>send({kind:'choice',choice:'skip'})}>不储藏</button>
    {:else if input.kind==='projectCube'}<p>选择一个尚被覆盖的方块，立即领取释放奖励。</p>{#each input.cards||[] as id}<button disabled={busy} on:click={()=>send({kind:'choice',choice:id})}>{cubes[id]||id}</button>{/each}
    {:else if input.kind==='freeBuilding'}<p>选择免费建筑，再点地图定位；形状、连接和建造II门槛照常检查。</p><div class="building-supply">{#each buildTargets as target (target.target)}<BuildingChoice kind={target.kind} cells={target.cells} active={bonusTarget?.target===target.target} disabled={busy} onclick={()=>bonusBuildTarget=target.target}/>{/each}</div>{#if exercise?.suggestedCells}<button disabled={busy} on:click={()=>{buildAnchor=null;cells=[...exercise!.suggestedCells!]}}>选择本题免费建筑位置</button>{/if}<button class="primary" disabled={busy||!bonusTarget||cells.length!==bonusTarget.cells.length} on:click={()=>send({kind:'choice',target:bonusTarget?.target,cells})}>确认免费建造所选建筑</button>{#if !isSponsorBuildingFallback}<button disabled={busy} on:click={()=>send({kind:'choice',choice:'skip'})}>跳过免费建造</button>{/if}
    {:else if input.kind==='posturing'}<p>姿态：免费建造至多 {input.count} 座亭子，逐座选择并结算覆盖奖励。</p><div class="free-small-buildings">{#each ['kiosk','pavilion'] as kind}<BuildingChoice {kind} cells={[{q:0,r:0}]} caption={'免费'+label(kind)} active={freeSmallKind===kind} disabled={busy} onclick={()=>freeSmallKind=kind}/>{/each}</div><p>在下方地图选择1格；仍需遵守相邻、建造II和贩售亭间距规则。</p><button class="primary" disabled={busy||cells.length!==1} on:click={()=>send({kind:'choice',target:freeSmallKind,cells})}>确认免费建亭</button><button disabled={busy} on:click={()=>send({kind:'choice',choice:'skip'})}>结束姿态建造</button>
    {:else if input.kind==='unusedProject'}<p>选择1张未入局的基础保护项目加入手牌；此时不支持项目。</p><CardChoices fullCard={true} cards={referencedCards(input.cards||[]).map(card=>({card,caption:'加入手牌',disabled:busy}))} title="未入局保护项目" onselect={id=>send({kind:'choice',choice:id})}/><button disabled={busy} on:click={()=>send({kind:'choice',choice:'skip'})}>不拿项目</button>
    {:else if input.kind==='harborAfter'}<p>商业港口：本回合尚未使用，可以弃1张手牌获得3钱币。</p><CardChoices cards={hand.map(card=>({card,caption:'弃置换3钱币',disabled:busy}))} {selected} title="商业港口弃牌" onselect={selectCard}/><button class="primary" disabled={busy||!p.hand.includes(selected)} on:click={()=>send({kind:'choice',cards:[selected]})}>港口弃牌 · 获得3钱币</button><button disabled={busy} on:click={()=>send({kind:'choice',choice:'skip'})}>不用港口，结束行动</button>
    {:else if input.kind==='perception'}<p>只从本次新抽出的牌中保留 {input.count} 张，其他弃掉。</p><CardChoices fullCard={true} cards={referencedCards(input.cards||[]).map(card=>({card,caption:picks.includes(card.id)?'将保留':'将弃置',disabled:busy}))} selected={picks} title="洞察力新牌" onselect={toggleTarget}/><button class="primary" disabled={busy||picks.length!==input.count} on:click={()=>send({kind:'choice',cards:picks})}>保留所选新牌</button>
    {:else if input.kind==='animalPouch'||input.kind==='mapPouch'}<p>可垫入 0–{input.count} 张手牌（当前已选 {picks.length} / {input.count} 张），每张获得 {input.kind==='mapPouch'?input.cards?.[0]:2} 魅力；垫入的牌不提供图标。</p>{#if input.kind==='animalPouch'}<small>{input.source.startsWith('removed:')?'来源人物已离园：所选牌直接弃置，已触发的魅力仍正常结算。':`垫牌归属：${input.source==='ab_pouch'?'育儿袋能力':(find(input.source)?.name||input.source)}；该动物放归时，其下的牌一起弃置。`}</small>{/if}<CardChoices cards={hand.map(card=>({card,caption:picks.includes(card.id)?'已选垫入':'垫入此牌',disabled:busy}))} selected={picks} title="选择垫入手牌" onselect={toggleTarget}/><button class="primary" disabled={busy||picks.length>input.count} on:click={()=>send({kind:'choice',cards:picks})}>{picks.length?`确认垫入 ${picks.length} 张手牌`:'不垫入，跳过'}</button>
    {:else if input.kind==='freeBuild2'}<button class="primary" disabled={busy||cells.length!==2} on:click={()=>send({kind:'choice',cells})}>确认免费建造</button><button disabled={busy} on:click={()=>send({kind:'choice',choice:'skip'})}>跳过免费建造</button>
    {:else if input.kind==='takeInRange'}{#if input.source==='association_4'}<p>协会4 II：免费取1张牌替代捐赠。按当前声望范围选择，不推进休息；选完才滑动协会卡。不能再继续本次派工。</p>{/if}<button class="primary" disabled={busy} on:click={()=>send({kind:'choice',choice:'deck'})}>从牌库抽 1 张</button><CardChoices cards={publicTakeOptions} title="取展示区卡牌" onselect={id=>takePublic(id)}/>
    {:else if input.kind==='marineHunter'}<div class="animal-hunter-proof"><GameIcon kind="cards" size={35}/><p>动物行动已滑动。你可以展示全部动物园手牌，证明没有动物，再狩猎 {input.count}；终局计分卡牌不展示，翻出的冲浪不生效。</p><button class="primary" disabled={busy} on:click={()=>send({kind:'choice',choice:'reveal'})}>展示手牌并狩猎 {input.count}</button><button disabled={busy} on:click={()=>send({kind:'choice',choice:'skip'})}>跳过动物2狩猎</button></div>
    {:else if input.kind==='marineClever'&&input.count>0}<p>先支付 {input.count} 钱币，再选择要移动的行动卡。这两步可分别撤回。</p><button class="primary" disabled={busy||p.money<input.count} on:click={()=>send({kind:'choice',choice:'pay'})}>支付 {input.count} 钱币执行机灵</button><button disabled={busy} on:click={()=>send({kind:'choice',choice:'skip'})}>跳过本次机灵</button>
 {:else if input.kind==='marineClever'||input.kind==='marineCleverMove'}<p>卡牌行动已正常滑动。{input.kind==='marineCleverMove'?'费用已支付，可以':input.count?'本次可付 '+input.count+' 钱币':'本次可免费'}把任一行动卡移至1，不执行该行动。</p>{#each p.actions as a}<ActionChoice card={actionReference(library,a.kind,a.variant,s.ruleset)} kind={a.kind} upgraded={a.upgraded} disabled={busy} caption={input.kind==='marineCleverMove'?'已付款 · 移至 1':'免费 · 移至 1'} ariaLabel={(input.kind==='marineCleverMove'?'已付款 · ':'免费 · ')+'移动'+label(a.kind)+'到 1'} onclick={()=>send({kind:'choice',choice:'move',target:a.kind})}/>{/each}{#if input.kind==='marineClever'}<button disabled={busy} on:click={()=>send({kind:'choice',choice:'skip'})}>跳过本次机灵</button>{/if}
 {:else if input.kind==='clever'}<p>正常滑动已完成。可把任一行动卡移到 1，不执行该行动。</p>{#each p.actions as a}<ActionChoice card={actionReference(library,a.kind,a.variant,s.ruleset)} kind={a.kind} upgraded={a.upgraded} disabled={busy} caption="机灵 · 移至 1" ariaLabel={'移动'+label(a.kind)+'到 1'} onclick={()=>send({kind:'choice',target:a.kind})}/>{/each}<button disabled={busy} on:click={()=>send({kind:'choice',choice:'skip'})}>跳过</button>
    {:else if input.kind.startsWith('boost_')}<p>仅调整行动卡顺序，不执行行动。</p><button class="primary" disabled={busy} on:click={()=>send({kind:'choice',choice:'5'})}>移至强度 5</button><button disabled={busy} on:click={()=>send({kind:'choice',choice:'1'})}>移至强度 1</button><button disabled={busy} on:click={()=>send({kind:'choice',choice:'skip'})}>跳过</button>
    {:else if input.kind==='snapRefill'}<button class="primary" disabled={busy} on:click={()=>send({kind:'choice',choice:'refill'})}>先补满展示区，再精选第 2 张</button><button disabled={busy} on:click={()=>send({kind:'choice',choice:'skip'})}>保留空位，直接精选第 2 张</button>
    {:else if input.kind==='snap'}<CardChoices cards={publicTakeOptions} title="精选展示区卡牌" onselect={id=>takePublic(id)}/>
    {:else if input.kind==='hunter'||input.kind==='resistance'}<p>选择保留 1 张：</p><CardChoices fullCard={true} cards={referencedCards(input.kind==='hunter'?s.revealed.filter(id=>find(id)?.kind==='animal'):input.cards||[]).map(card=>({card,caption:'保留此牌',disabled:busy}))} title={input.kind==='hunter'?'狩猎动物':'抵抗终局计分卡牌'} onselect={id=>send({kind:'choice',cards:[id]})}/>
    {:else if input.kind==='sun_bathing'||input.kind==='adapt'}<p>已选 {picks.length} / {input.count}。点击{input.kind==='adapt'?'终局计分卡牌':'手牌'}切换选择。</p>{#if input.kind==='adapt'}<CardChoices cards={referencedCards(p.objectives||[]).map(card=>({card,caption:picks.includes(card.id)?'将弃置':'保留',disabled:busy}))} selected={picks} title="选择弃置终局计分卡" onselect={chooseCard}/>{/if}<button class="primary" disabled={busy||(input.kind==='adapt'?picks.length!==input.count:picks.length>input.count)} on:click={()=>send({kind:'choice',cards:picks})}>确认选择</button>{/if}
   {:else if pending?.kind==='upgrade'||pending?.kind==='milestone'}<p>{trServer(pending.reason,$locale)}</p>{#each p.actions.filter(a=>!a.upgraded) as a (a.kind)}<ActionChoice card={actionReference(library,a.kind,a.variant,s.ruleset)} kind={a.kind} upgraded={a.upgraded} disabled={busy} caption={t($locale,'升级为 II 面','Upgrade to II')} ariaLabel={t($locale,'升级'+label(a.kind),'Upgrade '+labelL(a.kind,'en'))} onclick={()=>send({kind:'choice',choice:'upgrade',target:a.kind})}/>{/each}{#if pending.kind==='milestone'}<button disabled={busy} on:click={()=>send({kind:'choice',choice:'worker'})}>{t($locale,'解锁 1 名协会事务员','Gain 1 Association Worker')}</button>{/if}
   {:else if pending?.kind==='objective'}<p>{trServer(pending.reason,$locale)}</p>{#if simultaneousChoice}<div class="simultaneous-status" aria-label={t($locale,'多人同时选择进度','Simultaneous Status')}>{#each simultaneousStatus as st}<span class:ready={!st.waiting}>{st.name} · {st.waiting?t($locale,'选择中','Choosing'):t($locale,'已完成','Done')}</span>{/each}</div>{/if}<CardChoices cards={referencedCards(p.objectives||[]).map(card=>({card,caption:t($locale,'点击弃置此终局卡','Click to Discard'),disabled:busy}))} title={t($locale,'弃置终局计分卡','Discard Final Scoring Card')} onselect={id=>send({kind:'choice',choice:id})}/>
   {:else if pending?.kind==='conservationBonus'}<button class="primary" disabled={busy} on:click={()=>send({kind:'choice',choice:'money'})}>{t($locale,'领取 5 钱币','Gain 5 Money')}</button>
   {/if}
<HeldBonusControls tiles={heldBonusTiles} selected={useBonus} onchoose={chooseHeldBonus}/>
{#if placement&&pending?.kind!=='buildNext'}<PlacementControls cells={placement.cells} kind={placement.kind} caption={placement.caption} rotation={buildRotation} flip={buildFlip} allowFlip={placement.allowFlip} disabled={busy} placed={!!cells.length} onrotate={()=>buildRotation=(buildRotation+1)%6} onflip={()=>buildFlip=!buildFlip}/>{/if}
{#if !replaying&&!s.inBreak&&s.active===s.you&&p.discardBoostUnlocked&&!p.discardBoostUsed&&(idle||r?.input?.kind==='extraAction'||r?.input?.kind==='hypnosisAction'||r?.input?.kind==='repeatAction'&&!r.repeatX)}<div class="map-discard-boost" aria-label={t($locale,'地图弃牌增强','Map Discard Boost')}><p>{t($locale,'T1 · 本回合可弃1张手牌增强 +1','T1 · Discard 1 hand card for +1 strength this turn')}</p><CardChoices cards={hand.map(card=>({card,caption:t($locale,'弃牌增强 +1','Discard for +1'),disabled:busy}))} selected={discardBoost} title={t($locale,'选择增强用牌','Select Card to Discard')} onselect={id=>discardBoost=discardBoost===id?'':id}/>{#if discardBoost}<button on:click={()=>discardBoost=''}>{t($locale,'取消弃牌增强','Cancel Discard Boost')}</button>{/if}</div>{/if}{#if p.harborAvailable&&r?.action!=='venom_repair'&&!replaying&&r?.input?.kind!=='harborAfter'}<details class="harbor-operation"><summary>{t($locale,'商业港口 · 弃1张手牌获得3钱币','Commercial Harbor · Discard 1 -> +3 Money')}</summary><CardChoices cards={hand.map(card=>({card,caption:t($locale,'弃置 · 获得3钱币','Discard -> +3 Money'),disabled:busy}))} title={t($locale,'商业港口','Commercial Harbor')} onselect={id=>send({kind:'harbor',cards:[id]})}/></details>{/if}
   {/if}</section></div><div class="bga-left"><BoardScale baseWidth={900} maxScale={3} responsiveBelow={640}><section class="market"><div class="section-heading"><h2>{t($locale,'展示区','Display')}</h2></div><div class="card-row"><div class="market-grid">{#each displaySlots as id,i (i+':'+id)}{@const dCard=displayCards[i]}{#if id&&dCard}<div class="ai-card-wrap">{#if aiTop1CardIds.has(id)}<span class="ai-card-chip" aria-label={t($locale,'AI 一选推荐','AI Top-1 Pick')}>{t($locale,'★ AI 一选','★ AI #1')}</span>{/if}<TableCard motionKey={'card:'+id} card={dCard} slot={i+1} markOwner={s.displayMarks?.[id]!==undefined?s.players[s.displayMarks[id]].name:null} markSeat={s.displayMarks?.[id]??0} playableBadge={match&&idle&&inReputationRange(i)&&cardStatus(id,s)?.playable===true&&(['animal','sponsor'].includes(dCard.kind||''))} highlighted={!!hintHighlight?.cardIds.includes(id)} onhover={h=>hoveredCardId=h?id:''} actionable={selectableCards.has(id)||takeableCards.has(id)||rootPublic||publicEffectCards.has(id)} selected={selected===id&&selectableCards.has(id)||rootPublic&&marketPicks.includes(i)||publicEffectCards.has(id)&&(r?.input?.kind==='sharkAttack'?picks.includes(id):selected===id)} actionLabel={publicEffectCards.has(id)?(r?.input?.kind==='mark'?t($locale,'标记展示区卡牌 ','Mark display card '):t($locale,'鲨鱼袭击展示区卡牌 ','Shark Attack display card '))+id:diggingActive?t($locale,'刨挖展示区卡牌 ','Dig display card ')+id:rootPublic?t($locale,'选择展示区卡牌 ','Select display card ')+id:takeableCards.has(id)?t($locale,'取展示区卡牌 ','Take display card ')+id+' '+cardNameL(dCard,$locale):selectableCards.has(id)?t($locale,'选择展示区卡牌 ','Select display card ')+id+' '+cardNameL(dCard,$locale):''} onselect={()=>{if(publicEffectCards.has(id)){pickPublicEffect(id);return}if(rootPublic){pickRootPublic(id);return}marketSlot=i;if(selectableCards.has(id))pickCard(id);else if(takeableCards.has(id)){takePublic(id)}else detail=dCard||null}}/></div>{:else}<DisplaySlot slot={i+1} hidden={s.phase==='setup'||s.phase==='actionDraft'}/>{/if}{/each}</div></div><ReputationTrack players={s.players} overflowBonus={s.ruleset==='marine'?s.bonusTiles?.reputation?.[0]||'':undefined} bonusActive={!busy&&!replaying&&pending?.kind==='reputationBonus'} onreward={id=>send({kind:'choice',choice:id})}/></section><section class="zoo" data-viewed-seat={zooPlayer.id} class:other-zoo={!ownZoo}><div class="section-heading"><h2>{ownZoo?t($locale,'你的动物园','Your Zoo'):t($locale,zooPlayer.name+'的动物园',zooPlayer.name+"'s Zoo")} <small>{t($locale,'地图 ','Map ')}{zooPlayer.mapId}</small></h2><span>{s.ruleset==='marine'?t($locale,'海洋世界','Marine Worlds'):t($locale,'基础版','Base Game')} · {peaceful?t($locale,'和平模式 · 蓝框能力','Peaceful Mode'):t($locale,'标准互动模式','Standard')}</span></div><div class="live-icon-strip">{#each ['africa','europe','asia','americas','australia','bird','predator','herbivore','primate','reptile','sea_animal','science','water','rock'] as tag}<span title={labelL(tag,$locale)}><GameIcon kind={tag} size={20}/><b data-motion-key={'zoo-icon:'+zooPlayer.id+':'+tag} data-motion-value={zooPlayer.icons?.[tag]||0}>{zooPlayer.icons?(zooPlayer.icons[tag]||0):'—'}</b></span>{/each}<span>{t($locale,'地图 ','Map ')}{zooPlayer.mapId}</span></div><div class="live-zoo-composite"><div class="live-zoo-notepad"><div class="notepad-name"><div class="zoo-switcher" aria-label={t($locale,'切换动物园','Switch Zoo')}><button aria-label={t($locale,'上一个玩家的动物园','Previous zoo')} on:click={()=>cycleZoo(-1)}>‹</button><b>{zooPlayer.name}</b><button aria-label={t($locale,'下一个玩家的动物园','Next zoo')} on:click={()=>cycleZoo(1)}>›</button></div><div class="zoo-seat-tabs">{#each s.players as seat}<button class:active={seat.id===zooPlayer.id} aria-label={t($locale,'查看 '+seat.name+' 的动物园','View '+seat.name+"'s zoo")} aria-pressed={seat.id===zooPlayer.id} on:click={()=>viewZoo(seat.id)}><WorkerToken seat={seat.id} size={18}/></button>{/each}</div>{#if !ownZoo&&!spectating}<button class="return-own-zoo" on:click={()=>viewZoo(s.you)}>{t($locale,'返回我的动物园','Back to My Zoo')}</button>{/if}<span data-motion-key={'available-workers:'+zooPlayer.id} data-motion-value={zooPlayer.available}><WorkerToken seat={zooPlayer.id} size={22}/>{zooPlayer.available} {t($locale,'可用','Avail.')}</span><strong>{mapNameL(zooMap||zooPlayer.mapId,$locale)}</strong><FullCoverageReward map={zooMap}/></div><WorkerReserve map={zooMap} workers={zooPlayer.workers} seat={zooPlayer.id}/><div class="live-project-cubes">{#each zooMap?.projectCubeBonuses||[] as bonus}<div data-motion-key={'cube:'+zooPlayer.id+':'+bonus.id} data-motion-value={zooPlayer.bonuses?.includes(bonus.id)?'claimed':'available'} class:claimed={zooPlayer.bonuses?.includes(bonus.id)}><i></i><MapReward effects={bonus.immediate} recurring={!!bonus.income.length}/></div>{/each}</div></div><div class="live-zoo-land"><LiveZoo ownerKey={zooPlayer.id} previewEnclosures={hoverEligibleEnclosures} choosingEnclosure={ownZoo&&!busy&&!replaying&&(!!reconstructionPreview?.choosing||enclosureInput||pending?.kind==='animalNext'||r?.input?.kind==='wazaSmallAnimal')} eligibleEnclosures={enclosureInput?enclosureCandidates.map(e=>e.id):animalSelecting?housingCandidates.map(e=>e.id):null} onenclosure={chooseEnclosure} definition={zooMap} mapId={zooPlayer.mapId??''} board={zooBoard} enclosures={ownZoo&&reconstructionPreview?reconstructionPreview.enclosures:zooPlayer.enclosures} selected={enclosure} picking={ownZoo&&!busy&&!replaying&&(!!reconstructionPreview&&!reconstructionPreview.choosing||r?.input?.kind==='marineSponsorFour'&&r.upgraded&&!!(find(selected)?.facts as any)?.uniqueBuilding?.present||['posturing','engineerCopy','expandEnclosure','freeBuild2','freeBuilding','marketing','tokenSponsor'].includes(r?.input?.kind||'')||['buildNext','sponsorNext'].includes(pending?.kind||''))} picks={ownZoo?(reconstructionPreview?.picks||mapPlacementCells):[]} onpick={pickHex} preview={ownZoo?buildHoverCells:[]} onhover={h=>{if(r?.input?.kind==='reconstruction')reconstructionPlanner?.hoverAnchor(h);else buildHover=h}}/></div><ZooDevelopments developmentClaims={zooPlayer.developmentClaims} map={zooMap} partners={zooPlayer.partners} universities={zooPlayer.universities} associationUpgraded={!!zooPlayer.actions.find(a=>a.kind==='association')?.upgraded} ownerKey={zooPlayer.id}/></div>{#if zooPlayer.mapId==='9'}<div class="continent-markers" aria-label={t($locale,'洲区标记','Continent Markers')}>{#each ['africa','asia','europe','americas','australia'] as tag}<span data-motion-key={'continent:'+zooPlayer.id+':'+tag} data-motion-value={zooPlayer.claimedContinents?.includes(tag)?'claimed':'available'} class:claimed={zooPlayer.claimedContinents?.includes(tag)} data-continent={tag}><button class="continent-marker-button" class:chosen={r?.input?.kind==='continentReward'&&continentTarget===tag} aria-label={t($locale,'选择洲区标记 · ','Select continent · ')+labelL(tag,$locale)} aria-pressed={r?.input?.kind==='continentReward'&&continentTarget===tag} disabled={!ownZoo||busy||replaying||r?.input?.kind!=='continentReward'||!r.input.cards?.includes(tag)} on:click={()=>continentTarget=tag}><b>{labelL(tag,$locale)}</b><small>{zooPlayer.claimedContinents?.includes(tag)?t($locale,'已领取','Claimed'):t($locale,'标记保留','Available')}</small></button></span>{/each}</div>{/if}<div class="enclosure-legend">{#each zooPlayer.enclosures as e (zooPlayer.id+':'+e.id)}<span><b>{e.id}</b> {e.kind.startsWith('sponsor:')?cardNameL(find(e.kind.slice(8)),$locale):labelL(e.kind,$locale)} · {e.cells.length}{t($locale,' 格',' hex')}{e.animal?t($locale,' · 已占用',' · Occupied'):''}</span>{/each}</div><div class="actions">{#each zooPlayer.actions as a,i (a.kind)}{@const reference=actionReference(library,a.kind,a.variant,s.ruleset)}<button data-motion-key={'action:'+zooPlayer.id+':'+a.kind} data-motion-value={JSON.stringify([a.upgraded,a.variant,a.venom,a.constricted,zooPlayer.multipliers?.[a.kind]])} data-motion-effect="flip" class:venom={a.venom} class:constricted={a.constricted} class:hint-highlight={ownZoo&&!!hintHighlight?.actions.includes(a.kind)} class:ai-top1-action={ownZoo&&aiTop1ActionKind===a.kind} class:chosen={ownZoo&&match&&idle&&rootAction===a.kind} class:ready={ownZoo&&!!actionEntityIntent(a.kind)} disabled={!ownZoo||!actionEntityIntent(a.kind)} use:cardHover={reference} aria-label={trServer(actionEntityIntent(a.kind)?.label,$locale)||labelL(a.kind,$locale)} on:click={()=>pressActionEntity(a.kind)}><b class="action-power" title={t($locale,`槽位 ${i+1} · 当前强度（含缠绕） ${zooPlayer.actionStrengths?.[i]??i+1}`,`Slot ${i+1} · Strength ${zooPlayer.actionStrengths?.[i]??i+1}`)}>{zooPlayer.actionStrengths?.[i]??i+1}</b>{#if ownZoo&&aiTop1ActionKind===a.kind}<span class="ai-top1-chip" aria-label={t($locale,'AI 一选推荐','AI Top-1 Pick')}>{t($locale,'★ AI 一选','★ AI #1')}</span>{/if}{#if reference}<ActionFace card={reference} upgraded={a.upgraded} power={zooPlayer.actionStrengths?.[i]??i+1}/>{/if}{#if a.venom}<i class="venom-token" title={t($locale,'毒液：执行此卡可清毒；整回合未清除自己的毒时，末尾支付2钱币','Venom: play this card to clear, or pay 2 money at end of turn')}>{t($locale,'毒 −2','V -2')}</i>{/if}{#if a.constricted}<i class="attack-token" title={t($locale,'缠绕：每次执行减2，整组行动完成后移除','Constriction: -2 strength until resolved')}>{t($locale,'缠 −2','C -2')}</i>{/if}{#if zooPlayer.multipliers?.[a.kind]}<em title={t($locale,'每枚追加一次完整执行','Multiplier: extra full action')}>×{zooPlayer.multipliers[a.kind]+1}</em>{/if}</button>{/each}</div></section></BoardScale></div><div class="bga-middle"><BoardScale baseWidth={650} maxScale={3} responsiveBelow={640}><div class="live-communal-stack"><ConservationTrack players={s.players} bonuses={s.bonusTiles} activeBonus={!busy&&!replaying&&pending?.kind==='conservationBonus'?String(pending.count):''} onreward={id=>send({kind:'choice',choice:id})}/><PublishedProjects count={Math.max(2,s.players.length)} items={publishedProjects} unavailable={associationUnavailable('project')} onchoose={pending?.kind==='associationNext'?(id,i)=>supportProject(id,i):null} oninspect={card=>detail=card}/><section class="live-association"><div class="association-heading"><strong>{t($locale,'协会板图','Association Board')}</strong><small>{t($locale,'本轮可用任务','Available Tasks')}</small></div><AssociationBoard marine={s.ruleset==='marine'} onanimaluniversity={()=>{associationPanel='university';document.getElementById('table-action-controls')?.scrollIntoView({block:'start',behavior:'smooth'})}} donations={s.donations} players={s.players} hireAlternative={r?.variant===2&&!r.upgraded} universityOptions={r?.input?.kind==='free_university'?r.input.cards||[]:s.universityOptions||[]} donationCost={p.donationCost} supplies={s.associationSupplies} interactive={!spectating&&(pending?.kind==='associationNext'||['free_university','free_partner'].includes(r?.input?.kind||''))&&!replaying} unavailable={associationUnavailable} ontask={doAssociationTask}/></section></div><div class="bga-aux-panels">
<section class="base-projects"><div class="section-heading"><h2>{t($locale,'基础保护项目','Base Conservation Projects')}</h2><span>{s.players.length===2?t($locale,'2 人按顺序封左／中／右档','2P blocks left / mid / right'):t($locale,s.players.length+' 人 · 项目档位不封闭',s.players.length+'P · all slots open')}</span></div><div class="card-row">{#each s.projects.filter(q=>q.row!=='published'&&find(q.id)?.kind!=='project') as q}{#if find(q.id)}<div><ProjectStrip compact card={find(q.id)!} occupied={q.occupied} unavailable={associationUnavailable('project')} onchoose={pending?.kind==='associationNext'?i=>supportProject(q.id,i):null} onselect={()=>detail=find(q.id)||null}/><p>{q.occupied.map((n,i)=>`${$locale==='en'?['L','M','R'][i]:['左','中','右'][i]}:${n===-2?t($locale,'封闭','Blocked'):n>=0?t($locale,'已支持','Done'):t($locale,'空位','Open')}`).join(' · ')}</p></div>{/if}{/each}</div></section>

<section class="map-rule-summary">{#if zooMap?.mapSpecialAbility}<details><summary>{t($locale,`地图 ${zooPlayer.mapId} · ${zooMap.nameZh} · 特殊规则`,`Map ${zooPlayer.mapId} · ${mapNameL(zooMap,'en')} · Map Rule`)}</summary>{#if $locale==='zh'&&zooMap.mapSpecialAbility.rulesZh?.length}<ul>{#each zooMap.mapSpecialAbility.rulesZh as rule}<li>{rule}</li>{/each}</ul>{:else}<p>{mapSummaryL(zooMap,$locale)}</p>{/if}</details>{/if}</section><section class="map-status" aria-label={t($locale,'地图能力状态','Map Status')}><span>{t($locale,'基础强度 ','Slot Strengths ')}<b>{(zooPlayer.actionStrengths||[1,2,3,4,5]).join(' / ')}</b></span>{#if zooPlayer.mapId==='T1'}<span>{t($locale,'弃牌增强 ','Discard Boost ')}<b>{!zooPlayer.discardBoostUnlocked?t($locale,'未解锁','Locked'):zooPlayer.discardBoostUsed?t($locale,'本回合已用','Used'):t($locale,'本回合可用','Ready')}</b></span>{:else if zooPlayer.mapId==='11'}<span>{t($locale,'洞穴储藏 ','Cave Storage ')}<b>{zooPlayer.storedCount} / 3 · {t($locale,'收入 ','Inc ')}{2*zooPlayer.storedCount}</b></span>{:else}<span>{t($locale,'本次锁定强度 ','Locked Power ')}<b>{r?.power??'—'}</b></span>{/if}</section>
{#if ownZoo&&zooPlayer.stored?.length}<section class="storage"><div class="section-heading"><h2>{t($locale,'洞穴储藏','Cave Storage')}</h2><span>{t($locale,'仅你可见 · 随时取回 · 不计手牌上限','Private · Retrieve anytime')}</span></div><div class="stored-cards">{#each zooPlayer.stored as id}<button use:cardHover={find(id)||null} disabled={busy||replaying||r?.action==='venom_repair'} on:click={()=>send({kind:'returnStored',cards:[id]})}>{t($locale,'取回 ','Retrieve ')}{id} · {cardNameL(find(id),$locale)}</button>{/each}</div></section>{/if}
{#if zooPlayer.mapId==='10'}<section class="rescue-station"><div class="section-heading"><h2>{t($locale,'救助站','Rescue Station')} <small>{zooPlayer.rescued?.length||0} / 3</small></h2><span>{t($locale,'提供牌首图标 · 不执行自身效果','Provides icons only')}</span></div><div class="rescue-slots">{#each Array(3) as _,i}{@const id=zooPlayer.rescued?.[i]}{@const card=id?find(id):null}<button use:cardHover={card||null} class:occupied={!!id} disabled={!id} on:click={()=>detail=card||null}><small>{id?t($locale,'已救护 · ','Rescued · ')+id:t($locale,'空救护槽 ','Empty Slot ')+(i+1)}</small><strong>{card?cardNameL(card,$locale):t($locale,'等待救护动物','Empty')}</strong><span>{card?(card.tags||[]).map(tag=>labelL(tag,$locale)).join(' · ')+` · S${(card.facts as any)?.size}`:t($locale,'不占饲养区，不可放归','No enclosure needed')}</span></button>{/each}</div></section>{/if}
<section class="played"><div class="sponsor-state" aria-label={t($locale,'赞助商标记与持久选择','Sponsor Tokens & Choices')}>{#each Object.entries(zooPlayer.cardTokens||{}) as [id,n]}<span data-motion-key={'sponsor-token:'+zooPlayer.id+':'+id} data-motion-value={n}>{id} · {t($locale,'标记 ','Tokens ')}<b>{n}</b></span>{/each}{#each Object.entries(zooPlayer.sponsorChoices||{}) as [id,value]}<span data-motion-key={'sponsor-choice:'+zooPlayer.id+':'+id} data-motion-value={value}>{id} · <b>{value==='small'?t($locale,'已选小型','Small'):t($locale,'已选大型','Large')}</b></span>{/each}</div><div class="played-groups">{#each ['animal','sponsor'] as kind}{@const playedCards=zooPlayer.played.filter(id=>!zooPlayer.rescued?.includes(id)&&find(id)?.kind===kind)}<div><h2><GameIcon kind={kind==='animal'?'animals':'sponsors'} size={24}/>{kind==='animal'?t($locale,'园内动物','Played Animals'):t($locale,'赞助商','Played Sponsors')}</h2><div class="card-row played-stack" style={'grid-template-rows:'+(playedCards.length>2?`repeat(${Math.ceil(playedCards.length/2)-1},48px) `:'')+'auto'}>{#each playedCards as id (zooPlayer.id+':'+id)}<TableCard motionKey={'card:'+id} card={find(id)!} actionable={ownZoo&&playedTargets.has(id)} selected={ownZoo&&playedTargets.has(id)&&(['migration','symbiosis'].includes(r?.input?.kind||'')?selected===id:releaseAnimal===id)} actionLabel={(r?.input?.kind==='symbiosis'?t($locale,'选择共生动物 ','Symbiosis '):r?.input?.kind==='expedition'?t($locale,'远征移除人物 ','Expedition discard '):r?.input?.kind==='migration'?t($locale,'选择迁移动物 ','Migrate '):t($locale,'选择放归动物 ','Release '))+id} onselect={()=>ownZoo?pickPlayed(id):detail=find(id)||null}/>{:else}<div class="played-empty"></div>{/each}</div></div>{/each}</div></section></div></BoardScale></div><aside class="bga-log-rail"><TableSupply progress={s.break} limit={s.breakLimit} deck={s.deckCount} discard={s.discardCount}/><TurnTimer clock={view?.turnClock} {replaying}/>{#if match}<AiEvalBar state={s} you={s.you}/>{/if}{#if match&&live?.started&&!spectating}<AiCoachPanel room={live} {token} {busy} {replaying} resolveCard={find} onHighlight={v=>hintHighlight=v} onUndo={()=>send({kind:'undo',mode:'step'})} onReplay={replay} onExitReplay={()=>{view=live;replaying=false}}/>{/if}<PlayerPanels {s} {library} botSeats={live?.botSeats||[]} onview={viewZoo}/><PublicCardHistory room={live?.code||''} seq={view?.seq||0} cards={referencedCards(s.revealed||[])}/><section class="journal"><div class="section-heading"><h2>{t($locale,'结算记录','Action Log')}</h2><small>{live?.code}</small></div><div class="replay-controls" role="group" aria-label={t($locale,'回放控制','Replay Controls')}>{#if replaying&&$aiCoach.postGameAnalysis}<AiReplayCoachStrip seq={replaySeq} {busy} onJump={replay}/>{/if}<div class="replay-buttons"><button type="button" disabled={busy||prevTurnSeq===null} title={t($locale,'跳到上一回合开始','Jump to previous turn')} on:click={()=>prevTurnSeq!==null&&replay(prevTurnSeq)}>« {t($locale,'上一回合','Prev Turn')}</button><button type="button" disabled={busy||nextTurnSeq===null} title={t($locale,'跳到下一回合开始','Jump to next turn')} on:click={()=>nextTurnSeq!==null&&replay(nextTurnSeq)}>{t($locale,'下一回合','Next Turn')} »</button><button type="button" disabled={busy||replaySeq<=0} title={t($locale,'回退一步（上一事件）','Step back')} on:click={()=>replay(Math.max(0,replaySeq-1))}>‹ {t($locale,'上一步','Back')}</button><button type="button" disabled={busy||replaySeq>=replayMaxSeq} title={t($locale,'前进一步（下一事件）','Step forward')} on:click={()=>replay(Math.min(replayMaxSeq,replaySeq+1))}>{t($locale,'下一步','Next')} ›</button></div><label class="replay-slider"><span>{t($locale,`逐步回放 · ${replaySeq} / ${replayMaxSeq}（第 ${replayTurn} 回合）`,`Replay · ${replaySeq} / ${replayMaxSeq} (Turn ${replayTurn})`)}</span><input aria-label={t($locale,'逐步回放','Replay scrubber')} type="range" min="0" max={replayMaxSeq} value={replaySeq} disabled={busy||replayMaxSeq<=0} on:change={e=>replay(Number(e.currentTarget.value))}/></label></div><Journal entries={view?.journal} messages={s.messages} resolveCard={find} oninspect={c=>detail=c}/></section></aside></div>{#if !spectating}<CardTray bind:active={trayTab} bind:open={handOpen} handCount={p.hand.length} objectiveCount={p.objectives?.length||0}>
 {#if trayTab==='hand'}{#each hand as card (card.id)}<div class="hand-card" class:blocked-hand={handUnavailable(card)} use:cardHover={handUnavailable(card)?card:null}>{#if aiTop1CardIds.has(card.id)}<span class="ai-card-chip" aria-label={t($locale,'AI 一选推荐','AI Top-1 Pick')}>{t($locale,'★ AI 一选','★ AI #1')}</span>{/if}<TableCard motionKey={'card:'+card.id} {card} playableBadge={match&&idle&&idleHandCards.has(card.id)} highlighted={!!hintHighlight?.cardIds.includes(card.id)} discardBadge={pending?.kind==='keep'&&!picks.includes(card.id)||pending?.kind==='discard'&&picks.includes(card.id)} onhover={h=>hoveredCardId=h?card.id:''} disabled={handUnavailable(card)} disabledReason={trServer(cardStatus(card.id,s)?.reasons.join('；'),$locale)||t($locale,'当前操作不能选择这类卡牌','Not selectable for current action')} selected={['keep','discard'].includes(pending?.kind||'')||handInputActive&&!['harborAfter','storeCard'].includes(r?.input?.kind||'')?picks.includes(card.id):r?.input?.kind==='marineSponsorThree'?sponsorDiscard===card.id:selected===card.id||picks.includes(card.id)||sponsorDiscard===card.id} actionable={handInputActive||selectableCards.has(card.id)||idleHandCards.has(card.id)||['keep','discard'].includes(pending?.kind||'')} actionLabel={diggingActive?t($locale,'刨挖手牌 ','Dig hand card ')+card.id+' '+cardNameL(card,$locale):['keep','discard'].includes(pending?.kind||'')?t($locale,'选择手牌 ','Select hand card ')+card.id:handInputActive||selectableCards.has(card.id)||idleHandCards.has(card.id)?t($locale,'选择手牌 ','Select hand card ')+card.id+' '+cardNameL(card,$locale):''} onselect={()=>selectableCards.has(card.id)?pickCard(card.id):chooseCard(card.id)}/></div>{/each}
 {#if !hand.length}<p class="tray-empty">{t($locale,'暂无手牌','Hand is empty')}</p>{/if}
 {:else}{#each p.objectives||[] as id}{#if find(id)}<div class="hand-card"><TableCard motionKey={'card:'+id} card={find(id)!} selected={picks.includes(id)} actionable={!busy&&!replaying&&(pending?.kind==='objective'||r?.input?.kind==='adapt')} actionLabel={(pending?.kind==='objective'?t($locale,'弃掉终局计分卡牌 ','Discard Final Scoring '):r?.input?.kind==='adapt'?t($locale,'选择终局计分卡牌 ','Select Final Scoring '):t($locale,'查看终局计分卡牌 ','Inspect Final Scoring '))+id} onselect={()=>{if(busy||replaying){detail=find(id)||null;return}if(pending?.kind==='objective')send({kind:'choice',choice:id});else if(r?.input?.kind==='adapt')chooseCard(id);else detail=find(id)||null}}/></div>{/if}{:else}<p class="tray-empty">{t($locale,'暂无终局计分卡牌','No Final Scoring cards')}</p>{/each}{/if}
 </CardTray>{/if}
 {:else if !match}<section class="empty"><h2>选择上方的一道练习</h2></section>{/if}
{#if pending&&r?.input?.kind==='scavenging'&&!replaying}{#key r.input.source+':'+(r.input.cards||[]).join(',')}<RevealedChoice cards={referencedCards(r.input.cards||[])} {busy} onconfirm={id=>send({kind:'choice',cards:[id]})} oninspect={card=>detail=card}/>{/key}{/if}
 
</div>

{#if detail}{#key detail.key}<CardRules card={detail} condition={cardConditions?.[detail.id]} setup={checkingSetup} displaySlot={(s?.display?.indexOf(detail.id)??-1)+1} onclose={()=>detail=null}/>{/key}{/if}
<CardHover conditions={cardConditions} setup={checkingSetup} display={s?.display||[]}/>{#if irreversibleReason}<IrreversibleConfirm reason={irreversibleReason} onanswer={answerConfirmation}/>{/if}{#if forceUndoConfirm}<ForceUndoConfirm requiresConsent={forceUndoConfirm.requiresConsent} stepsReverted={forceUndoConfirm.stepsReverted} targetSeq={forceUndoConfirm.targetSeq} targetTurn={forceUndoConfirm.targetTurn} includesOthers={forceUndoConfirm.includesOthers} isReplayTarget={forceUndoConfirm.isReplayTarget} onanswer={answerForceUndoConfirm}/>{/if}

{#if !match&&(pickerOpen||(!s&&!busy))}<div class="exercise-picker-shade"></div><div class="exercise-picker" role="dialog" aria-modal="true" aria-label="选择练习" tabindex="-1"><div class="picker-top"><div><h2>选择规则演练 <span class="ex-progress-pill">已演练 {completedExerciseCount} / {exercises.length||94}</span></h2><p>输入牌名、行动或关键字快速定位 · {exercises.length} 道（纯 Go 规则沙盒，非 AI 战术题）</p></div><input aria-label="搜索练习" bind:value={exerciseQuery} placeholder="搜索练习 / 卡牌 / 规则"/><button type="button" class="ex-hint-btn" aria-pressed={$aiCoach.exerciseShowHints} on:click={toggleExerciseShowHints}>{$aiCoach.exerciseShowHints?'教学提示格：开':'独立演练：开'}</button>{#if nextUncompletedExercise}<button type="button" disabled={busy} on:click={()=>start(nextUncompletedExercise.id)}>下一道未演练</button>{/if}{#if s}<button on:click={()=>pickerOpen=false}>返回桌面</button>{/if}</div><Fit><div class="exercise-list">{#each exercises.filter(item=>(item.title+item.description+item.goal).includes(exerciseQuery)) as item}<button class:active={s?.exercise===item.id} class:done-item={completedExerciseSet.has(item.id)} disabled={busy} title={item.title+' · '+item.goal} on:click={()=>start(item.id)}><small>{item.set==='marine'?'海洋':'基础'}{#if completedExerciseSet.has(item.id)} · ✓ 已演练{/if}</small><strong>{item.title}</strong><span>{item.goal}</span></button>{/each}</div></Fit></div>{/if}












<style>
 .hand-card{position:relative}
 .blocked-hand :global(button.table-card:disabled){pointer-events:none}
 .takeover-notice{display:flex;align-items:center;justify-content:center;gap:14px;flex-wrap:wrap;padding:12px 18px;margin:8px 0;background:#fff1cb;border:1px solid #c79437;border-radius:8px;color:#503b15}.takeover-notice button{min-width:110px}
 .force-undo-banner{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap;padding:9px 14px;margin:6px 7px 0;background:#fef3e2;border:1.5px solid #d97706;border-radius:7px;color:#78350f;font-size:12.5px;line-height:1.45;box-shadow:0 2px 6px #78350f1a}
 .force-undo-banner .fu-text{flex:1 1 240px;min-width:0}
 .force-undo-banner .fu-actions{display:flex;align-items:center;gap:7px;flex:none;flex-wrap:wrap}
 .force-undo-banner button{height:30px;padding:0 12px;border-radius:5px;font-size:12px;font-weight:700;cursor:pointer;border:1px solid transparent}
 .force-undo-banner .fu-approve{background:#1f6f54;border-color:#195944;color:#fff}
 .force-undo-banner .fu-approve:hover:not(:disabled){background:#195944}
 .force-undo-banner .fu-reject{background:#fbe4df;border-color:#cc6b5a;color:#8a2415}
 .force-undo-banner .fu-reject:hover:not(:disabled){background:#f6d0c8}
 .force-undo-banner .fu-cancel{background:#fff8eb;border-color:#c99043;color:#78350f}
 .force-undo-banner .fu-voted{font-weight:700;color:#1f6f54;font-size:12px}
 .force-undo-notice{display:flex;align-items:center;justify-content:space-between;gap:8px;padding:6px 12px;margin:5px 7px 0;border-radius:6px;background:#eef3eb;border:1px solid #96b09f;color:#234636;font-size:12px;line-height:1.4}
 .force-undo-notice.approved{background:#e2f2e7;border-color:#5fa177;color:#1a5634}
 .force-undo-notice.rejected{background:#fbe7e2;border-color:#d18373;color:#8b2718}
 .force-undo-notice button{border:0;background:transparent;color:inherit;font-size:16px;line-height:1;cursor:pointer;padding:2px 5px}
 .replay-bar-actions{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
 .replay-force-undo{height:36px;padding:0 13px;border:1px solid #cf8b46;border-radius:5px;background:#fcede0;color:#7e3a0f;font-size:12.5px;font-weight:700;cursor:pointer}
 .replay-force-undo:hover:not(:disabled){background:#f8ddc6;border-color:#b45309}
 .migration-housing{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:18px;width:100%;align-items:start}.migration-destination{border-top:1px solid #b6b693;margin-top:10px;padding-top:7px;min-width:0}

.continent-choices{display:flex;flex-wrap:wrap;gap:7px;margin:8px 0}.continent-choice{box-sizing:border-box;width:88px;height:66px;display:flex;flex-direction:column;align-items:center;justify-content:center;gap:3px;border:1px solid #8d9879;border-radius:5px;background:#f0e7be;color:#405c4b}.continent-choice b{font:12px/16px Arial,'Microsoft YaHei',sans-serif}.continent-choice.chosen,.continent-marker-button.chosen{outline:2px solid #b98223;outline-offset:-2px}.continent-marker-button{width:100%;height:100%;border:0;padding:5px;background:transparent;color:inherit;font:inherit;display:flex;flex-direction:column;align-items:center;justify-content:center}.continent-marker-button:disabled{opacity:1;cursor:default}.continent-marker-button:not(:disabled){cursor:pointer}.continent-marker-button small{display:block}
.repeat-sponsor-mode{display:flex;gap:8px;margin:8px 0}.repeat-sponsor-mode button{display:flex;align-items:center;gap:5px;justify-content:center;width:140px;height:38px;border:1px solid #87937a;background:#f5edce;color:#435646;border-radius:4px;font:12px/18px Arial,'Microsoft YaHei',sans-serif}.repeat-sponsor-mode .chosen{outline:2px solid #b98223;outline-offset:-2px}

.device-transfer-menu{position:relative;flex:none;font-size:13px}.device-transfer-menu>summary{cursor:pointer;list-style:none;padding:6px 10px;border:1px solid #a1b6a7;border-radius:6px;white-space:nowrap}.device-transfer-popover{position:fixed;left:12px;right:12px;top:max(64px,env(safe-area-inset-top));z-index:10000;width:auto;max-width:380px;max-height:calc(100dvh - 88px);overflow:auto;box-sizing:border-box;margin-left:auto;padding:14px;border:1px solid #a1b6a7;border-radius:8px;background:#f4f5e8;color:#173b2e;box-shadow:0 8px 24px #0003;white-space:normal}.device-transfer-popover input{display:block;width:100%;box-sizing:border-box;margin:8px 0}.device-transfer-popover button{margin:4px;min-height:44px;touch-action:manipulation}.device-transfer-popover p{margin:8px 0}.device-transfer-panel{margin:8px 12px;padding:12px;border:1px solid #a1b6a7;border-radius:8px;background:#f4f5e8;color:#173b2e}.device-transfer-panel button{margin:4px}.device-transfer-panel p{margin:8px 0}
.sound-toggle{height:27px;min-height:27px;padding:2px 8px;border:1px solid #8aab9c;border-radius:5px;background:#edf2e4;color:#345449;font-size:11px;cursor:pointer;white-space:nowrap}
.sound-toggle[aria-pressed=true]{background:#dbeadd;border-color:#4d8b6f;font-weight:700}
.action-status-banner{flex:1 1 100%;display:flex;flex-wrap:wrap;gap:6px}
.action-status-banner span{padding:4px 9px;border-radius:5px;font-size:12px;font-weight:700}
.banner-venom{background:#f1e3fc;border:1px solid #853bc2;color:#541f82}
.banner-constricted{background:#fce2eb;border:1px solid #c82a5f;color:#821439}
.score-formula,.score-bonuses{font-size:11px;color:#4f665a}
.final-round-pill{display:inline-flex;align-items:center;gap:4px;flex:0 1 auto;max-width:100%;padding:3px 9px;border-radius:999px;background:#fff0e6;border:1px solid #d96b38;color:#9a3412;font-size:11px;font-weight:700;line-height:1.25;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;box-shadow:0 1px 2px #9a34121a}
.final-round-pill.from-break{background:#fef3c7;border-color:#d97706;color:#92400e;box-shadow:0 1px 2px #92400e1a}
.ai-card-wrap{position:relative;min-width:0;width:100%}
.ai-card-chip{position:absolute;left:4px;bottom:26px;z-index:6;pointer-events:none;padding:2px 6px;border-radius:4px;border:1px solid #d5e6da;background:#276b57eb;color:#f6fae9;font-size:10px;font-weight:700;line-height:1.2;white-space:nowrap;box-shadow:0 1px 4px #18291c55}
.ai-top1-chip{position:absolute;left:50%;bottom:4px;transform:translateX(-50%);z-index:5;pointer-events:none;padding:2px 6px;border-radius:4px;border:1px solid #f0e3a9;background:#2f6d5df0;color:#f8f7ee;font-size:10px;font-weight:700;line-height:1.2;white-space:nowrap;box-shadow:0 1px 4px #16251c55}
.ai-action-wrap{position:relative;display:inline-flex;flex:none;min-width:0}
.ai-action-wrap.ai-top1-wrap :global(.action-choice){border-color:#2f6d5d;box-shadow:0 0 0 2px #467d7088}
.ai-dock-top1-chip{position:absolute;left:50%;top:-9px;transform:translateX(-50%);z-index:6;pointer-events:none;padding:1px 6px;border-radius:999px;border:1px solid #f0e3a9;background:#2f6d5d;color:#f8f7ee;font-size:10px;font-weight:700;line-height:1.3;white-space:nowrap;box-shadow:0 1px 3px #16251c55}
@media(max-width:1080px){:global(.bga-action-bar .control .match-action-picker){padding-top:8px}.ai-dock-top1-chip{top:-8px;font-size:9px;padding:1px 4px}}
@media(max-width:640px){.ai-action-wrap{display:flex;width:100%}.ai-dock-top1-chip{font-size:8.5px;padding:1px 3px}}
:global(.actions>button){position:relative}
:global(.actions>button.ai-top1-action){outline:2px solid #467d70;outline-offset:2px;border-radius:5px}
.ai-feedback-banner{display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap;margin:6px 7px 0;padding:6px 10px;border-radius:5px;border:1px solid #aebdb0;background:#edf1e9;color:#23332a;font-size:12px;line-height:1.4;box-shadow:0 1px 3px #352c211a;position:relative;z-index:2;max-width:calc(100% - 14px);box-sizing:border-box}
.ai-feedback-banner.top1{background:#dce9c9;border-color:#6e8b58;color:#23462d}
.ai-feedback-banner.good{background:#dceff2;border-color:#538b96;color:#214b54}
.ai-feedback-banner.diverge{background:#fdf1d4;border-color:#c69a3b;color:#5c4213}
.ai-fb-text{flex:1 1 200px;min-width:0}
.ai-fb-text em{font-style:normal;font-variant-numeric:tabular-nums;font-weight:700}
.ai-fb-actions{display:flex;align-items:center;gap:5px;flex:none}
.ai-fb-actions button{min-height:28px;padding:2px 8px;border:1px solid currentColor;border-radius:4px;background:#ffffffaa;color:inherit;font-size:11px;font-weight:700;cursor:pointer}
.ai-fb-actions button:hover:not(:disabled){background:#fff}
.ai-seq-banner{flex-direction:column;align-items:stretch;gap:5px}
.ai-seq-main{display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap;width:100%}
.ai-seq-agree{font-variant-numeric:tabular-nums}
.ai-seq-details{margin:2px 0 0;padding:5px 8px 4px 22px;border-top:1px dashed currentColor;font-size:11.5px;line-height:1.5;list-style:decimal}
.ai-seq-details li{margin:1px 0}
.ai-seq-details em{font-style:normal;font-variant-numeric:tabular-nums;font-weight:700}
.ai-seq-alt{opacity:.9}
.ex-progress-pill{display:inline-flex;align-items:center;padding:3px 8px;border-radius:999px;border:1px solid #8aab9c;background:#e3ede3;color:#244732;font-size:11px;font-weight:700;font-variant-numeric:tabular-nums;white-space:nowrap}
.ex-hint-btn{background:#edf2e4!important;color:#345449!important;border-color:#8aab9c!important}
.ex-hint-btn[aria-pressed=true]{background:#dbeadd!important;border-color:#4d8b6f!important}
.exercise-snap-picker{display:grid;gap:6px;margin:6px 0;padding:8px 10px;border-radius:6px;border:1px solid #c3d1be;background:#f7f9f1}
.exercise-snap-picker p{margin:0;font-size:12px;color:#2c4d3e}
:global(.picker-top){flex-wrap:wrap;gap:10px}
:global(.exercise-list button.done-item){background:#edf3e6!important;border-color:#74936a!important}
:global(.exercise-list button.done-item small){color:#2f5242!important;font-weight:700}
@media(max-width:640px){
 .migration-housing{grid-template-columns:minmax(0,1fr);gap:10px}
 .repeat-sponsor-mode{flex-wrap:wrap}
 .repeat-sponsor-mode button{flex:1 1 120px;width:auto}
 .takeover-notice{padding:10px 12px;gap:8px;font-size:12px}
 .device-transfer-menu{font-size:11.5px}
 .device-transfer-menu>summary{padding:4px 8px;min-height:28px;display:inline-flex;align-items:center}
 .sound-toggle,.ex-progress-pill{height:28px;min-height:28px;font-size:11px;padding:2px 7px}
 .final-round-pill{white-space:normal;border-radius:8px;font-size:11px}
 .ai-feedback-banner{margin:5px 5px 0;max-width:calc(100% - 10px);padding:7px 9px;gap:6px;font-size:11.5px}
 .ai-fb-actions{width:100%;justify-content:flex-end;flex-wrap:wrap}
 .ai-fb-actions button{min-height:32px;padding:3px 9px}
 .ai-card-chip{left:3px;bottom:23px;font-size:9px;padding:1px 4px}
 .ai-top1-chip{font-size:9px;padding:1px 5px}
}
</style>
