import {cardKindNames} from './terminology';
import type {CardLiveValues} from './types';
export type ReferenceCard={key:string;id:string;set:string;kind:string;name:string;nameEn:string;tags:string[];numbers:{label:string;value:string|number}[];requirements:string[];rules:string[];timing:string[];notes:string[];sources:string[];facts:unknown;liveValues?:CardLiveValues;displayMode?:'peaceful';engine:{status:string;reason:string}};
export type ReferenceDeck={schemaVersion:number;title:string;counts:Record<string,number>;physicalCardCount:number;cards:ReferenceCard[];actions:ReferenceCard[];status:{completeCardIdentity:boolean;allEffectsImplemented:boolean;missing:string[]};sources:{label:string;url:string}[]};
export const kindNames=cardKindNames;
