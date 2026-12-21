import type { ITheme } from "@xterm/xterm";
import { readColorToken, readToken } from "@/shared/lib/tokens";

const ANSI = [
  "black", "red", "green", "yellow", "blue", "magenta", "cyan", "white",
] as const;

function capitalize(word: string): string {
  return word.charAt(0).toUpperCase() + word.slice(1);
}

/** The terminal colours, from the design tokens like every other surface (ADR-013, ADR-014). */
export function terminalTheme(style: CSSStyleDeclaration = getComputedStyle(document.documentElement)): ITheme {
  const color = (variable: string) => readColorToken(style, variable);
  const palette = Object.fromEntries(
    ANSI.flatMap((name) => [
      [name, color(`--ansi-${name}`)],
      [`bright${capitalize(name)}`, color(`--ansi-bright-${name}`)],
    ]),
  );
  return {
    ...palette,
    background: color("--bg"),
    foreground: color("--text"),
    cursor: color("--text"),
    cursorAccent: color("--bg"),
    selectionBackground: color("--terminal-selection"),
  };
}

export function terminalFont(style: CSSStyleDeclaration = getComputedStyle(document.documentElement)): string {
  return readToken(style, "--font-mono");
}
