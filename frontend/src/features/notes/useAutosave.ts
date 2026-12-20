import { useCallback, useEffect, useLayoutEffect, useRef } from "react";

/**
 * Calls `save` once typing has paused for `delayMs`; `flush` saves a pending change at once (close, leave).
 * A save that fails (its promise rejects) puts its value back unless newer text is already waiting, so the
 * next flush (more typing, closing the drawer, leaving the page) tries again instead of losing it.
 */
export function useAutosave(save: (value: string) => Promise<unknown>, delayMs: number) {
  const pending = useRef<string | null>(null);
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);
  const saveRef = useRef(save);
  useLayoutEffect(() => {
    saveRef.current = save;
  });

  const flush = useCallback(() => {
    if (timer.current) clearTimeout(timer.current);
    timer.current = null;
    if (pending.current !== null) {
      const value = pending.current;
      pending.current = null;
      saveRef.current(value).catch(() => {
        pending.current ??= value;
      });
    }
  }, []);

  const schedule = useCallback(
    (value: string) => {
      pending.current = value;
      if (timer.current) clearTimeout(timer.current);
      timer.current = setTimeout(flush, delayMs);
    },
    [flush, delayMs],
  );

  useEffect(() => flush, [flush]);

  return { schedule, flush };
}
