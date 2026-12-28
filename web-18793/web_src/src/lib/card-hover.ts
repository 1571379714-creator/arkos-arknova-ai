import {writable} from 'svelte/store';
import type {ReferenceCard} from './reference-types';

type Hover = {card:ReferenceCard; anchor:DOMRect; owner:HTMLElement};
export const hoveredCard = writable<Hover|null>(null);
let current:Hover|null=null;
let timer:ReturnType<typeof setTimeout>|undefined;
hoveredCard.subscribe(value=>current=value);
export function keepCardHover(){clearTimeout(timer)}
export function closeCardHover(){clearTimeout(timer);hoveredCard.set(null)}
export function leaveCardHover(){clearTimeout(timer);timer=setTimeout(closeCardHover,180)}

// One shared preview, outside scaled boards. Hover never selects or plays a card.
export function cardHover(node:HTMLElement, card:ReferenceCard|null){
 let value=card;
 const open=()=>{if(!value)return;keepCardHover();timer=setTimeout(()=>{if(value&&node.isConnected)hoveredCard.set({card:value,anchor:node.getBoundingClientRect(),owner:node})},350)};
 const isTouchOnly=()=>typeof window!=='undefined'&&window.matchMedia?.('(hover: none)').matches;
 const enter=(e:PointerEvent)=>{if(e.pointerType==='mouse'||e.pointerType==='pen')open()};
 const focus=(e:FocusEvent)=>{if(!isTouchOnly()&&(e.target as HTMLElement)?.matches(':focus-visible'))open()};
 node.addEventListener('pointerenter',enter);node.addEventListener('pointerleave',leaveCardHover);
 node.addEventListener('focusin',focus);node.addEventListener('focusout',leaveCardHover);node.addEventListener('pointerdown',closeCardHover);
 return {
  update(next:ReferenceCard|null){
   const changed=next?.key!==value?.key;value=next;
   if(current?.owner===node){
    if(next)hoveredCard.set({card:next,anchor:node.getBoundingClientRect(),owner:node});else closeCardHover();
   }else if(changed&&node.matches(':hover'))open();
  },
  destroy(){if(current?.owner===node)closeCardHover();node.removeEventListener('pointerenter',enter);node.removeEventListener('pointerleave',leaveCardHover);node.removeEventListener('focusin',focus);node.removeEventListener('focusout',leaveCardHover);node.removeEventListener('pointerdown',closeCardHover)},
 };
}
