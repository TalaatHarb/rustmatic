import { useEffect, useState } from 'react';

/** Height lost to the on-screen keyboard before we treat it as open. */
const THRESHOLD = 150;

/**
 * Tracks the visual viewport so the layout can follow the on-screen keyboard: `height` is the
 * visible height while the keyboard is open (iOS overlays the keyboard without resizing the
 * layout viewport), otherwise null.
 */
export function useVirtualKeyboard(enabled: boolean): number | null {
  const [height, setHeight] = useState<number | null>(null);

  useEffect(() => {
    const vv = window.visualViewport;
    if (!enabled || !vv) return;
    // The tallest visual viewport seen at the current width is the keyboard-less height.
    let width = window.innerWidth;
    let full = vv.height;
    const update = () => {
      if (window.innerWidth !== width) {
        width = window.innerWidth;
        full = vv.height;
      }
      full = Math.max(full, vv.height, window.innerHeight);
      const open = full - vv.height > THRESHOLD && Math.abs(vv.scale - 1) < 0.01;
      setHeight(open ? Math.round(vv.height) : null);
      // iOS scrolls the document to reveal the focused field; the app keeps its own scrolling.
      if (open && window.scrollY) window.scrollTo(0, 0);
    };
    update();
    vv.addEventListener('resize', update);
    vv.addEventListener('scroll', update);
    return () => {
      vv.removeEventListener('resize', update);
      vv.removeEventListener('scroll', update);
    };
  }, [enabled]);

  return enabled ? height : null;
}
