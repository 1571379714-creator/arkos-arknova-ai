export type RoomSession={code:string;token:string;localTokens:string[]};

function decode(value:string|null):unknown {
 try{return value?JSON.parse(value):null}catch{return null}
}
function session(value:unknown):RoomSession|null {
 if(!value||typeof value!=='object')return null;
 const s=value as Record<string,unknown>;
 if(typeof s.code!=='string'||!/^[A-Fa-f0-9]{8}$/.test(s.code)||typeof s.token!=='string'||!s.token)return null;
 return {code:s.code.toUpperCase(),token:s.token,localTokens:Array.isArray(s.localTokens)?s.localTokens.filter((t):t is string=>typeof t==='string'):[]};
}

// Same-origin saved credentials only. A room name is never proof of identity.
// Do not delete credentials on network/HTTP failures: a tunnel outage is not logout.
export async function restoreRoomSession<T>(current:string|null,history:string|null,invited:string|null,load:(s:RoomSession)=>Promise<T>):Promise<{session:RoomSession;room:T}|null>{
 const main=session(decode(current));
 const rawHistory=decode(history);
 const past=(Array.isArray(rawHistory)?rawHistory:[]).map(session).filter((s):s is RoomSession=>s!==null);
 const target=invited?.toUpperCase()||main?.code||past[0]?.code;
 const seen=new Set<string>();
 const candidates=[main,...past].filter((s):s is RoomSession=>{
  if(!s||s.code!==target||seen.has(s.token))return false;
  seen.add(s.token);return true;
 });
 for(const saved of candidates){
  try{return {session:saved,room:await load(saved)}}catch(e){
   const status=(e as {status?:number})?.status;
   if(status!==401&&status!==403)throw e;
  }
 }
 if(candidates.length)throw Error('未能恢复已保存的房间身份；请使用原浏览器和原网址重连。保存的身份未删除。');
 return null;
}
