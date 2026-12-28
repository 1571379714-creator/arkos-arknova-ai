<script lang="ts">
 import AppealIncome from './AppealIncome.svelte';
 import {appealIncomeHint} from './appeal-income';
 import GameIcon from './GameIcon.svelte';
 import {cardHover} from './card-hover';
 import {actionReference} from './action-card';
 import {liveScore} from './live-score';
 import {ownPlayerFirst} from './turn-clock';
 import type {ExerciseState} from './types';
 import {label} from './types';
 import type {ReferenceDeck} from './reference-types';
 import {locale,t,labelL,trServer} from './i18n';
 export let s:ExerciseState;
 export let library:ReferenceDeck|null=null;
 export let botSeats:number[]=[];
 export let onview:(seat:number)=>void;
</script>
<section class="player-panels">{#each ownPlayerFirst(s.players,s.you) as seat (seat.id)}<div class="live-player" class:current-turn={s.phase==='playing'&&s.active===seat.id} aria-current={s.phase==='playing'&&s.active===seat.id?'true':undefined} class:blue={seat.id===1} class:green={seat.id===2} class:gold={seat.id===3}><div class="live-player-name"><b>{seat.name}{botSeats.includes(seat.id)?t($locale,' · 机器人',' · Bot'):''}{s.phase==='playing'&&s.active===seat.id?t($locale,' · 当前回合',' · Active'):''}</b><span>{seat.id===s.you?t($locale,'你的视角','You'):t($locale,'对手','Opponent')}</span></div><button class="inspect-zoo" on:click={()=>onview(seat.id)}>{t($locale,'查看动物园与已打出的牌','Inspect Zoo & Played Cards')}</button><div class="live-score" title={s.phase==='ended'?t($locale,'已包含终局结算','Includes final scoring'):t($locale,'当前双轨分数（BGA计分方式），不含尚未结算的终局奖励','Live track score (100-point scale), excluding final scoring cards')}><span>{s.phase==='ended'?t($locale,'最终分数','Final Score'):t($locale,'实时分数','Live Score')}</span><strong data-motion-key={'score:'+seat.id} data-motion-value={s.phase==='ended'?seat.score:liveScore(seat.appeal,seat.conservation)} aria-label={seat.name+t($locale,' · 分数',' · Score')}>{s.phase==='ended'?seat.score:liveScore(seat.appeal,seat.conservation)}</strong></div><div class="player-numbers">{#each [{kind:'money',value:seat.money},{kind:'x',value:seat.x},{kind:'reputation',value:seat.reputation},{kind:'conservation',value:seat.conservation},{kind:'appeal',value:seat.appeal},{kind:'cards',value:seat.handCount}] as stat}<span title={stat.kind==='appeal'?trServer(appealIncomeHint(seat.appeal),$locale):labelL(stat.kind,$locale)}><GameIcon kind={stat.kind} size={24}/><b data-motion-key={'stat:'+seat.id+':'+stat.kind} data-motion-value={stat.value}>{stat.value}</b></span>{/each}</div><AppealIncome appeal={seat.appeal} seat={seat.id}/><div class="player-mini-actions">{#each seat.actions as a,i (a.kind)}<span data-motion-key={'mini-action:'+seat.id+':'+a.kind} data-motion-value={JSON.stringify([a.upgraded,a.variant,a.venom,a.constricted])} data-motion-effect="flip" use:cardHover={actionReference(library,a.kind,a.variant,s.ruleset)} title={labelL(a.kind,$locale)+' '+(a.upgraded?'II':'I')+(a.venom?t($locale,' · 毒液',' · Venom'):'')+(a.constricted?t($locale,' · 缠绕 −2',' · Constriction -2'):'')} class:venom={a.venom} class:constricted={a.constricted} class:upgraded={a.upgraded}><GameIcon kind={a.kind} size={23} framed={false}/><b>{i+1}</b>{#if a.venom}<i class="mini-status venom">{t($locale,'毒','V')}</i>{/if}{#if a.constricted}<i class="mini-status constricted">{t($locale,'缠','C')}</i>{/if}</span>{/each}</div><div class="live-player-icons">{#each ['africa','europe','asia','americas','australia','bird','predator','herbivore','primate','reptile','sea_animal','science','water','rock'] as tag}<span title={labelL(tag,$locale)}><GameIcon kind={tag} size={24}/><b data-motion-key={'player-icon:'+seat.id+':'+tag} data-motion-value={seat.icons?.[tag]||0}>{seat.icons?(seat.icons[tag]||0):'—'}</b></span>{/each}</div></div>{/each}</section>
<style>
 :global(div.exercise-shell.bga-layout .live-player.current-turn){background:#edf2dd;outline:2px solid #527b43;outline-offset:1px;box-shadow:0 0 0 4px #527b431c}
 :global(div.exercise-shell.bga-layout .live-player.current-turn .live-player-name){font-weight:700}
 :global(div.exercise-shell.bga-layout .live-player.current-turn .live-player-name>span){color:#355d31;background:#d8e5c8;border-radius:3px;padding:2px 4px}
</style>

