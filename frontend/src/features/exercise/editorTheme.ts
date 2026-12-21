import type * as Monaco from "monaco-editor";
import { readColorToken } from "@/shared/lib/tokens";

export const EDITOR_THEME = "lab";

/** Monarch token -> the `--syntax-*` token it takes its colour from (same palette as static code). */
const RULES: readonly [token: string, variable: string, fontStyle?: string][] = [
  ["keyword", "--syntax-token-keyword"],
  ["string", "--syntax-token-string"],
  ["string.escape", "--syntax-token-string-expression"],
  ["comment", "--syntax-token-comment", "italic"],
  ["number", "--syntax-token-constant"],
  ["constant", "--syntax-token-constant"],
  ["type", "--syntax-token-constant"],
  ["type.identifier", "--syntax-token-constant"],
  ["keyword.directive", "--syntax-token-keyword"],
  ["annotation", "--syntax-token-function"],
  ["delimiter", "--syntax-token-punctuation"],
  ["identifier", "--syntax-foreground"],
];

/** Defines the editor theme from the current design tokens. Call again after a theme switch. */
export function defineEditorTheme(monaco: typeof Monaco): void {
  const style = getComputedStyle(document.documentElement);
  const color = (variable: string) => readColorToken(style, variable);
  monaco.editor.defineTheme(EDITOR_THEME, {
    base: "vs",
    inherit: true,
    rules: RULES.map(([token, variable, fontStyle]) => ({
      token,
      foreground: color(variable).slice(1),
      ...(fontStyle ? { fontStyle } : {}),
    })),
    colors: {
      "editor.background": color("--bg"),
      "editor.foreground": color("--syntax-foreground"),
      "editorLineNumber.foreground": color("--faint-line"),
      "editorLineNumber.activeForeground": color("--muted"),
      "editor.lineHighlightBackground": color("--bg-subtle"),
      "editor.lineHighlightBorder": color("--bg-subtle"),
      "editorCursor.foreground": color("--text"),
      "editorIndentGuide.background1": color("--line-soft"),
      "editorWhitespace.foreground": color("--line-strong"),
      "editorWidget.background": color("--bg"),
      "editorWidget.border": color("--line"),
      "focusBorder": color("--focus"),
    },
  });
}
