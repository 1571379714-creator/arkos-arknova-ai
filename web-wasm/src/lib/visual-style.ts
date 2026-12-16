import { writable, type Writable } from 'svelte/store';

export type VisualStyle = 'original' | 'reference';
export const VISUAL_STYLE_STORAGE_KEY = 'arknova-visual-style';

const preference = writable<VisualStyle>('original');

export function setVisualStyle(_value: VisualStyle): void {
  preference.set('original');
}

export const visualStyle: Writable<VisualStyle> = {
  subscribe: preference.subscribe,
  set: () => preference.set('original'),
  update: () => preference.set('original')
};

export function initializeVisualStyle(): void {
  preference.set('original');
}
