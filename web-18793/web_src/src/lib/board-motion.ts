/** Animate only semantic tabletop changes. Stable keys allow pieces/cards to travel
 * between containers; values opt in to highlighting or flipping a changed face. */
export type BoardMotionOptions = { scope?: string | number; muted?: boolean };
type Piece = { node: Element; parent: Element | null; index: number; rect: DOMRect; localWidth: number; localHeight: number; bounds?: DOMRect; value: string; effect: string; origin: string; destination: string; ghost: Element };

export function boardMotion(root: HTMLElement, options: BoardMotionOptions = {}) {
  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  let previous = new Map<string, Piece>();
  let ready = false;
  let destroyed = false;
  let resetFrame = 0;
  const running = new Set<Animation>();
  const ghosts = new Set<HTMLElement>();

  function snapshot() {
    const result = new Map<string, Piece>();
    for (const node of root.querySelectorAll('[data-motion-key]')) {
      const key = node.getAttribute('data-motion-key') || '';
      const rect = node.getBoundingClientRect();
      if (!key || !rect.width || !rect.height || result.has(key)) continue;
      const ghost = node.cloneNode(true) as Element;
      const style = getComputedStyle(node);
      if (ghost instanceof HTMLElement || ghost instanceof SVGElement) {
        // Root decoration may come from an ancestor selector (.markers i,
        // .worker-space span), which is absent when the ghost leaves the board.
        for (const name of ['font', 'color', 'background', 'border', 'border-radius', 'box-shadow', 'padding', 'display', 'text-align', 'line-height', 'align-items', 'justify-content', 'gap', 'grid-template-rows', 'grid-template-columns', 'overflow', 'fill', 'stroke', 'clip-path']) ghost.style.setProperty(name, style.getPropertyValue(name));
        ghost.style.pointerEvents = 'none';
        for (const name of Array.from(style)) if (name.startsWith('--')) ghost.style.setProperty(name, style.getPropertyValue(name));
      }
      result.set(key, { node, parent: node.parentElement, index: Array.from(node.parentElement?.children || []).indexOf(node), rect, localWidth: node instanceof HTMLElement ? node.offsetWidth || rect.width : rect.width, localHeight: node instanceof HTMLElement ? node.offsetHeight || rect.height : rect.height, bounds: node instanceof SVGGraphicsElement ? node.getBBox() : undefined, ghost, value: node.getAttribute('data-motion-value') || '', effect: node.getAttribute('data-motion-effect') || '', origin: node.getAttribute('data-motion-origin') || '', destination: node.getAttribute('data-motion-return') || '' });
    }
    return result;
  }

  function play(node: Element, frames: Keyframe[], duration = 480) {
    const animation = node.animate(frames, { duration, easing: 'cubic-bezier(.2,.75,.25,1)', fill: 'none' });
    running.add(animation);
    animation.finished.then(() => running.delete(animation), () => running.delete(animation));
    return animation;
  }

  // BoardScale can scale the whole tabletop. Translate in the piece's local
  // coordinates so its apparent travel still reaches the measured destination.
  function scaleOf(node: Element) {
    let x = 1, y = 1;
    for (let parent = node.parentElement; parent; parent = parent.parentElement) {
      const transform = getComputedStyle(parent).transform;
      if (transform !== 'none') {
        const matrix = new DOMMatrixReadOnly(transform);
        x *= Math.hypot(matrix.a, matrix.b) || 1;
        y *= Math.hypot(matrix.c, matrix.d) || 1;
      }
    }
    return { x, y };
  }

  function enter(piece: Piece, origin?: Piece) {
    if (origin) { fly(piece, piece, origin.rect); return; }
    const base = getComputedStyle(piece.node).transform;
    const transform = base === 'none' ? '' : base;
    play(piece.node, [
      { opacity: 0, transform: `translate(0, -12px) scale(.88) ${transform}`, transformOrigin: 'center', transformBox: 'fill-box' },
      { opacity: 1, transform: `translate(0, 0) scale(1) ${transform}`, transformOrigin: 'center', transformBox: 'fill-box' }
    ]);
  }

  function overlayFor(piece: Piece) {
    const overlay = document.createElement('div');
    overlay.setAttribute('aria-hidden', 'true');
    overlay.setAttribute('data-motion-ghost', '');
    overlay.inert = true;
    for (const element of [piece.ghost, ...piece.ghost.querySelectorAll('*')]) {
      // Ghosts must not participate in UI selectors or duplicate form IDs.
      if (element instanceof HTMLElement) element.removeAttribute('id');
      for (const attribute of Array.from(element.attributes)) if (attribute.name.startsWith('data-motion-')) element.removeAttribute(attribute.name);
    }
    Object.assign(overlay.style, { position: 'fixed', left: `${piece.rect.left}px`, top: `${piece.rect.top}px`, width: `${piece.rect.width}px`, height: `${piece.rect.height}px`, pointerEvents: 'none', zIndex: '1000', margin: '0' });
    if (piece.node instanceof SVGGraphicsElement) {
      const box = piece.bounds;
      if (!box) return undefined;
      const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
      svg.setAttribute('viewBox', `${box.x} ${box.y} ${box.width} ${box.height}`);
      svg.style.width = '100%'; svg.style.height = '100%'; svg.style.overflow = 'visible';
      svg.append(piece.ghost); overlay.append(svg);
    } else {
      const clone = piece.ghost as HTMLElement;
      Object.assign(clone.style, { position: 'relative', left: '0', top: '0', margin: '0', width: `${piece.localWidth}px`, minWidth: `${piece.localWidth}px`, maxWidth: `${piece.localWidth}px`, height: `${piece.localHeight}px`, minHeight: `${piece.localHeight}px`, maxHeight: `${piece.localHeight}px`, boxSizing: 'border-box', transform: `scale(${piece.rect.width / piece.localWidth}, ${piece.rect.height / piece.localHeight})`, transformOrigin: 'top left', transition: 'none' });
      overlay.append(clone);
    }
    document.body.append(overlay); ghosts.add(overlay);
    return overlay;
  }

  function removeAfter(animation: Animation, overlay: HTMLElement) {
    animation.finished.finally(() => { overlay.remove(); ghosts.delete(overlay); }).catch(() => {});
  }

  // The overlay sits outside scroll trays and scaled/clipped board containers.
  // It travels in viewport coordinates while the destination stays in layout.
  function fly(source: Piece, target: Piece, origin?: DOMRect) {
    const overlay = overlayFor(source);
    if (!overlay) { enter(target); return; }
    const start = origin || source.rect;
    const dx = start.left + start.width / 2 - source.rect.left - source.rect.width / 2;
    const dy = start.top + start.height / 2 - source.rect.top - source.rect.height / 2;
    const endX = target.rect.left + target.rect.width / 2 - source.rect.left - source.rect.width / 2;
    const endY = target.rect.top + target.rect.height / 2 - source.rect.top - source.rect.height / 2;
    play(target.node, [{ opacity: 0 }, { opacity: 0 }]);
    removeAfter(play(overlay, [
      { transform: `translate(${dx}px, ${dy}px) scale(${origin ? .55 : 1})`, opacity: origin ? 0 : 1 },
      { transform: `translate(${endX}px, ${endY}px) scale(${target.rect.width / source.rect.width}, ${target.rect.height / source.rect.height})`, opacity: 1 }
    ]), overlay);
  }

  function leave(piece: Piece, destination?: Piece) {
    const overlay = overlayFor(piece);
    if (!overlay) return;
    const dx = destination ? destination.rect.left + destination.rect.width / 2 - piece.rect.left - piece.rect.width / 2 : 0;
    const dy = destination ? destination.rect.top + destination.rect.height / 2 - piece.rect.top - piece.rect.height / 2 : -14;
    const animation = play(overlay, [{ opacity: .9, transform: 'translate(0, 0) scale(1)' }, { opacity: 0, transform: `translate(${dx}px, ${dy}px) scale(.85)` }], 360);
    removeAfter(animation, overlay);
  }

  function changed() {
    if (destroyed) return;
    const nodes = Array.from(root.querySelectorAll('[data-motion-key]')).filter(node => { const rect = node.getBoundingClientRect(); return rect.width && rect.height; });
    const semanticChanged = nodes.length !== previous.size || nodes.some(node => {
      const old = previous.get(node.getAttribute('data-motion-key') || '');
      return !old || old.node !== node || old.value !== (node.getAttribute('data-motion-value') || '') || old.parent !== node.parentElement || old.index !== Array.from(node.parentElement?.children || []).indexOf(node);
    });
    // Changing focus, a tooltip or a selection preview must leave a playing
    // move alone. Only marked game state and piece reordering trigger a batch.
    if (ready && !semanticChanged) return;
    // Cancel transforms before measuring final layout: rapid consecutive moves
    // otherwise measure an interpolated position and accumulate drift.
    for (const animation of running) animation.cancel();
    for (const ghost of ghosts) ghost.remove();
    ghosts.clear();
    const next = snapshot();
    if (ready && !options.muted && !reduced.matches) {
      const animatedContainers = new Set<Element>();
      const nestedIn = (node: Element | null, containers: Set<Element>) => {
        for (let parent = node; parent; parent = parent.parentElement) if (containers.has(parent)) return true;
        return false;
      };
      for (const [key, piece] of next) {
        // A project's cubes travel with its card. Animate the outer piece once
        // rather than applying the same translation again to every child.
        if (nestedIn(piece.parent, animatedContainers)) continue;
        const old = previous.get(key);
        if (!old) { enter(piece, next.get(piece.origin) || previous.get(piece.origin)); animatedContainers.add(piece.node); continue; }
        const dx = old.rect.left - piece.rect.left, dy = old.rect.top - piece.rect.top;
        const valueChanged = old.value !== piece.value;
        if (old.parent !== piece.parent && (Math.abs(dx) > 1 || Math.abs(dy) > 1)) {
          fly(old, piece); animatedContainers.add(piece.node);
        } else if (Math.abs(dx) > 1 || Math.abs(dy) > 1) {
          const scale = scaleOf(piece.node), base = getComputedStyle(piece.node).transform;
          const transform = base === 'none' ? '' : base;
          const flip = valueChanged && piece.effect === 'flip';
          play(piece.node, [{ transform: `translate(${dx / scale.x}px, ${dy / scale.y}px) ${flip ? 'scaleX(.08)' : ''} ${transform}`, opacity: flip ? .4 : 1 }, { transform: `translate(0, 0) ${transform}`, opacity: 1 }]);
          animatedContainers.add(piece.node);
        } else if (valueChanged) {
          if (piece.effect === 'flip') {
            const base = getComputedStyle(piece.node).transform, transform = base === 'none' ? '' : base;
            play(piece.node, [{ transform: `scaleX(.08) ${transform}`, opacity: .4 }, { transform: `scaleX(1) ${transform}`, opacity: 1 }], 400);
          } else {
            play(piece.node, [{ filter: 'brightness(1.45) drop-shadow(0 0 5px #e6b84c)', opacity: .68 }, { filter: getComputedStyle(piece.node).filter, opacity: 1 }], 520);
          }
        }
      }
      const removed = [...previous].filter(([key]) => !next.has(key));
      const removedNodes = new Set(removed.map(([, piece]) => piece.node));
      for (const [, piece] of removed) if (!nestedIn(piece.parent, removedNodes)) leave(piece, next.get(piece.destination) || previous.get(piece.destination));
    }
    previous = next;
  }

  function reset() {
    ready = false;
    cancelAnimationFrame(resetFrame);
    for (const animation of running) animation.cancel();
    for (const ghost of ghosts) ghost.remove();
    ghosts.clear();
    resetFrame = requestAnimationFrame(() => { if (!destroyed) { previous = snapshot(); ready = true; } });
  }

  const observer = new MutationObserver(changed);
  observer.observe(root, { subtree: true, childList: true, attributes: true, attributeFilter: ['data-motion-key', 'data-motion-value'] });
  // Resize and scrolling are layout changes, not moves made in the game.
  let observedWidth = root.getBoundingClientRect().width;
  const resize = new ResizeObserver(() => { const width = root.getBoundingClientRect().width; if (Math.abs(width - observedWidth) > 1) { observedWidth = width; reset(); } });
  resize.observe(root);
  const reposition = () => { previous = snapshot(); };
  const preferenceChanged = () => reset();
  reduced.addEventListener('change', preferenceChanged);
  window.addEventListener('scroll', reposition, true);
  window.addEventListener('resize', reposition);
  reset();
  return {
    update(next: BoardMotionOptions) {
      if (next.scope !== options.scope || next.muted !== options.muted) { options = next; reset(); }
      else options = next;
    },
    destroy() {
      destroyed = true; observer.disconnect(); resize.disconnect(); cancelAnimationFrame(resetFrame);
      window.removeEventListener('scroll', reposition, true); window.removeEventListener('resize', reposition);
      reduced.removeEventListener('change', preferenceChanged);
      for (const animation of running) animation.cancel();
      for (const ghost of ghosts) ghost.remove();
    }
  };
}
