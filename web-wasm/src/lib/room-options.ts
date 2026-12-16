import type {GameOptions} from './map-types';

// Compare settings by their meaning, including the server's null random maps.
export function roomOptionsKey(o:GameOptions):string {
 const random=o.mapMode==='random';
 return JSON.stringify([o.ruleset,!!o.peaceful,[...(o.promoPacks||[])].sort(),
  o.ruleset==='marine'?o.actionCards:'base',o.mapMode,
  random?[]:(o.maps||[]),
  random?[...(o.mapPool||[])].sort():[],
  random?!!o.allowDuplicateMaps:false]);
}
