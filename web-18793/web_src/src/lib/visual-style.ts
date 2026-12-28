import { get, writable, type Writable } from 'svelte/store';

export type VisualStyle = 'original' | 'reference' | 'image';
export const VISUAL_STYLE_STORAGE_KEY = 'arknova-visual-style';

const preference = writable<VisualStyle>('image');
let initialized = false;
const isVisualStyle = (value: unknown): value is VisualStyle =>
 value === 'original' || value === 'reference' || value === 'image';

export function setVisualStyle(value: VisualStyle): void {
 if (!isVisualStyle(value)) return;
 preference.set(value);
 if (typeof window === 'undefined') return;
 try { window.localStorage.setItem(VISUAL_STYLE_STORAGE_KEY, value); } catch { /* Use the current session when storage is unavailable. */ }
}

export const visualStyle: Writable<VisualStyle> = {
 subscribe: preference.subscribe,
 set: setVisualStyle,
 update: updater => setVisualStyle(updater(get(preference)))
};

/** Call on mount; server rendering always starts with the default artwork style. */
export function initializeVisualStyle(): void {
 if (typeof window === 'undefined' || initialized) return;
 initialized = true;
 try {
  const saved = window.localStorage.getItem(VISUAL_STYLE_STORAGE_KEY);
  preference.set(isVisualStyle(saved) ? saved : 'image');
 } catch { /* Keep the default when storage is unavailable. */ }
 window.addEventListener('storage', event => {
  if (event.key === VISUAL_STYLE_STORAGE_KEY || event.key === null) {
   preference.set(isVisualStyle(event.newValue) ? event.newValue : 'image');
  }
 });
}
