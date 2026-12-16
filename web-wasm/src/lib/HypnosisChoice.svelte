<script lang="ts">
 import SnapChoice from './SnapChoice.svelte';import ActionChoice from './ActionChoice.svelte';import BoostControl from './BoostControl.svelte';
 import {actionReference} from './action-card';import {label} from './types';import type {Player} from './types';import type {ReferenceDeck,ReferenceCard} from './reference-types';
 export let players:Player[]=[];export let actor:Player;export let input:{kind:string;count:number;cards?:string[]};export let library:ReferenceDeck|null=null;export let ruleset='base';export let display:string[]=[];export let disabled=false;export let boost=0;export let discardBoost='';export let onchoose:(c:Record<string,unknown>)=>void=()=>{};
 let chosen='';
 $: owner=players[input.count];
 $: options=owner?.actions.slice(0,3).filter(a=>input.cards?.includes(a.kind))||[];
 $: if(!options.some(a=>a.kind===chosen))chosen=options[0]?.kind||'';
 $: card=options.find(a=>a.kind===chosen);
 function base(kind:string){const slot=owner?.actions.findIndex(a=>a.kind===kind)??-1;if(slot<0)return 0;return (actor.actionStrengths?.[slot]??slot+1)+(actor.actions[slot]?.constricted?2:0)-(owner.actions[slot].constricted?2:0)}
 $: power=base(chosen)+boost+(discardBoost?1:0);
 function execute(mode='',slots:number[]=[]){onchoose({kind:'choice',action:chosen,mode,boost:mode==='x'?0:boost,discardBoost:mode==='x'?'':discardBoost,slots})}
</script>
<div class="hypnosis-choice" aria-label="催眠选择">
 {#if input.kind==='hypnosisTarget'}
  <p>选择魅力并列最高的玩家。选择自己时不执行催眠。</p><div class="targets">{#each input.cards||[] as id}<button {disabled} on:click={()=>onchoose({kind:'choice',choice:id})}>催眠目标 · {players[Number(id)]?.name||id}</button>{/each}</div>
 {:else}
  <p>借用 {owner?.name} 的前三槽行动卡；使用自己的资源，完成后移动对方的卡。</p>
  <BoostControl value={boost} max={actor.x} {disabled} label="催眠X增强" onchange={n=>boost=n}/>
  <div class="cards">{#each options as a}<ActionChoice card={actionReference(library,a.kind,a.variant,ruleset)} kind={a.kind} upgraded={a.upgraded} selected={chosen===a.kind} caption={'强度 '+(base(a.kind)+boost+(discardBoost?1:0))+' · '+(a.upgraded?'II':'I')} ariaLabel={'借用行动 · '+label(a.kind)} {disabled} onclick={()=>chosen=a.kind}/>{/each}</div>
  <div class="commands"><button class="primary" disabled={disabled||!chosen||power<1} on:click={()=>execute()}>执行借用行动 · 强度 {power}</button>{#if chosen==='sponsors'}<button disabled={disabled||power<1} on:click={()=>execute('money')}>借用赞助商 · 收入</button>{/if}<button disabled={disabled||!chosen||actor.x>=5} on:click={()=>execute('x')}>借用行动 · 改取1X</button></div>
  {#if chosen==='cards'}<SnapChoice {library} {display} variant={card?.variant||0} upgraded={!!card?.upgraded} {power} {disabled} title="催眠精选展示区" onchoose={slots=>execute('snap',slots)}/>{/if}
 {/if}
 <button {disabled} on:click={()=>onchoose({kind:'choice',choice:'skip'})}>跳过催眠</button>
</div>
<style>.hypnosis-choice{display:grid;gap:10px}.hypnosis-choice p{margin:0;font-size:13px}.cards,.targets,.commands{display:flex;gap:8px;flex-wrap:wrap}.hypnosis-choice>button,.targets button,.commands button{height:40px;min-width:150px;padding:6px 12px;border:1px solid #799187;border-radius:5px;background:#e6ebd4;color:#304e42;font-size:13px;cursor:pointer}.hypnosis-choice>button{justify-self:start}.commands button.primary{background:#397b7c;color:white}button:disabled{opacity:.45;cursor:default}</style>
