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
 export let s:ExerciseState;
 export let library:ReferenceDeck|null=null;
 export let botSeats:number[]=[];
 export let onview:(seat:number)=>void;
</script>
<section class="player-panels">{#each ownPlayerFirst(s.players,s.you) as seat (seat.id)}<div class="live-player" class:current-turn={s.phase==='playing'&&s.active===seat.id} aria-current={s.phase==='playing'&&s.active===seat.id?'true':undefined} class:blue={seat.id===1} class:green={seat.id===2} class:gold={seat.id===3}><div class="live-player-name"><b>{seat.name}{botSeats.includes(seat.id)?' · 机器人':''}{s.phase==='playing'&&s.active===seat.id?' · 当前回合':''}</b><span>{seat.id===s.you?'你的视角':'对手'}</span></div><button class="inspect-zoo" on:click={()=>onview(seat.id)}>查看动物园与已打出的牌</button><div class="live-score" title={s.phase==='ended'?'已包含终局结算':'当前双轨分数（BGA计分方式），不含尚未结算的终局奖励'}><span>{s.phase==='ended'?'最终分数':'实时分数'}</span><strong data-motion-key={'score:'+seat.id} data-motion-value={s.phase==='ended'?seat.score:liveScore(seat.appeal,seat.conservation)} aria-label={seat.name+' · 分数'}>{s.phase==='ended'?seat.score:liveScore(seat.appeal,seat.conservation)}</strong></div><div class="player-numbers">{#each [{kind:'money',value:seat.money},{kind:'x',value:seat.x},{kind:'reputation',value:seat.reputation},{kind:'conservation',value:seat.conservation},{kind:'appeal',value:seat.appeal},{kind:'cards',value:seat.handCount}] as stat}<span title={stat.kind==='appeal'?appealIncomeHint(seat.appeal):label(stat.kind)}><GameIcon kind={stat.kind} size={24}/><b data-motion-key={'stat:'+seat.id+':'+stat.kind} data-motion-value={stat.value}>{stat.value}</b></span>{/each}</div><AppealIncome appeal={seat.appeal} seat={seat.id}/><div class="player-mini-actions">{#each seat.actions as a,i (a.kind)}<span data-motion-key={'mini-action:'+seat.id+':'+a.kind} data-motion-value={JSON.stringify([a.upgraded,a.variant,a.venom,a.constricted])} data-motion-effect="flip" use:cardHover={actionReference(library,a.kind,a.variant,s.ruleset)} title={label(a.kind)+' '+(a.upgraded?'II':'I')+(a.venom?' · 毒液':'')+(a.constricted?' · 缠绕 −2':'')} class:venom={a.venom} class:constricted={a.constricted} class:upgraded={a.upgraded}><GameIcon kind={a.kind} size={23} framed={false}/><b>{i+1}</b>{#if a.venom}<i class="mini-status venom">毒</i>{/if}{#if a.constricted}<i class="mini-status constricted">缠</i>{/if}</span>{/each}</div><div class="live-player-icons">{#each ['africa','europe','asia','americas','australia','bird','predator','herbivore','primate','reptile','sea_animal','science','water','rock'] as tag}<span title={label(tag)}><GameIcon kind={tag} size={24}/><b data-motion-key={'player-icon:'+seat.id+':'+tag} data-motion-value={seat.icons?.[tag]||0}>{seat.icons?(seat.icons[tag]||0):'—'}</b></span>{/each}</div></div>{/each}</section>
<style>
 :global(div.exercise-shell.bga-layout .live-player.current-turn){background:#edf2dd;outline:2px solid #527b43;outline-offset:1px;box-shadow:0 0 0 4px #527b431c}
 :global(div.exercise-shell.bga-layout .live-player.current-turn .live-player-name){font-weight:700}
 :global(div.exercise-shell.bga-layout .live-player.current-turn .live-player-name>span){color:#355d31;background:#d8e5c8;border-radius:3px;padding:2px 4px}
</style>

