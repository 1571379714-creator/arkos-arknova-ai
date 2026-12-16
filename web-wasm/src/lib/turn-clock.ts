import type {Player} from './types';

export type TurnClock={key:string;player:number;startedAt:number;serverNow:number;stoppedAt?:number};

export function ownPlayerFirst(players:Player[],you:number):Player[]{
 const own=players.find(player=>player.id===you);
 return own?[own,...players.filter(player=>player.id!==you)]:[...players];
}

// The server sample supplies elapsed time; the browser only adds monotonic time
// since receipt, so a wrong local clock cannot change the displayed duration.
export function turnElapsed(clock:TurnClock|undefined,sinceReceipt=0):number{
 if(!clock||!Number.isFinite(clock.startedAt)||!Number.isFinite(clock.serverNow))return 0;
 return Math.max(0,(clock.stoppedAt||clock.serverNow)-clock.startedAt+(clock.stoppedAt?0:Math.max(0,sinceReceipt)));
}

export function formatTurnElapsed(milliseconds:number):string{
 const seconds=Math.floor(Math.max(0,milliseconds)/1000),minutes=Math.floor(seconds/60);
 return `${String(minutes).padStart(2,'0')}:${String(seconds%60).padStart(2,'0')}`;
}
