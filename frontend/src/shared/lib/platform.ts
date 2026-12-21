/** Keyboard conventions that differ per platform, so every editor and the terminal name the same keys. */

export const IS_MAC = typeof navigator !== "undefined" && /Mac|iPhone|iPad/.test(navigator.userAgent);

/** The modifier of app shortcuts (run, check): ⌘ on a Mac, Ctrl elsewhere. */
export const MOD_KEY = IS_MAC ? "⌘" : "Ctrl";

/**
 * Toggles "Tab moves focus" inside a code editor or the terminal, which otherwise keep Tab for indenting
 * and completion. The keys are Monaco's own binding, reused by the terminal so there is one to learn.
 */
export const TAB_TRAP_KEY = IS_MAC ? "Ctrl+Shift+M" : "Ctrl+M";

export function isTabTrapToggle(event: Pick<KeyboardEvent, "key" | "ctrlKey" | "shiftKey" | "altKey" | "metaKey">): boolean {
  if (event.key.toLowerCase() !== "m" || !event.ctrlKey || event.altKey || event.metaKey) return false;
  return event.shiftKey === IS_MAC;
}
