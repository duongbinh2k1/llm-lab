/** Syntax highlighting for static code blocks, loaded on first use: only the languages lessons use. */
import type { HighlighterCore } from "shiki/core";

/** Colours come from the `--syntax-*` tokens in tokens.css, so code follows the app theme. */
export const HIGHLIGHT_THEME = "lab";

const LANGUAGE_ALIASES: Record<string, string> = {
  py: "python",
  python: "python",
  cpp: "cpp",
  "c++": "cpp",
  cc: "cpp",
  c: "cpp",
  cu: "cpp",
  cuda: "cpp",
  sh: "bash",
  bash: "bash",
  shell: "bash",
  console: "bash",
  json: "json",
  yaml: "yaml",
  yml: "yaml",
};

/** The registered grammar for a fence's info string, or null to show plain text. */
export function grammarFor(language: string | undefined): string | null {
  if (!language) return null;
  return LANGUAGE_ALIASES[language.toLowerCase()] ?? null;
}

/** Grammars load one by one, on first use: the C++ grammar alone is several hundred kB. */
const GRAMMARS: Readonly<Record<string, () => Promise<unknown>>> = {
  python: () => import("@shikijs/langs/python"),
  cpp: () => import("@shikijs/langs/cpp"),
  bash: () => import("@shikijs/langs/bash"),
  json: () => import("@shikijs/langs/json"),
  yaml: () => import("@shikijs/langs/yaml"),
};

let highlighter: Promise<HighlighterCore> | null = null;
const loaded = new Map<string, Promise<void>>();

function core(): Promise<HighlighterCore> {
  highlighter ??= (async () => {
    const [{ createCssVariablesTheme, createHighlighterCore }, { createJavaScriptRegexEngine }] = await Promise.all([
      import("shiki/core"),
      import("shiki/engine/javascript"),
    ]);
    return createHighlighterCore({
      themes: [createCssVariablesTheme({ name: HIGHLIGHT_THEME, variablePrefix: "--syntax-", fontStyle: true })],
      langs: [],
      engine: createJavaScriptRegexEngine(),
    });
  })();
  return highlighter;
}

/** A highlighter that knows `grammar` (a value returned by grammarFor). */
export async function loadHighlighter(grammar: string): Promise<HighlighterCore> {
  const h = await core();
  const importer = GRAMMARS[grammar];
  if (!importer) throw new Error(`no grammar ${grammar}`);
  let ready = loaded.get(grammar);
  if (!ready) {
    ready = importer().then((mod) => h.loadLanguage((mod as { default: Parameters<HighlighterCore["loadLanguage"]>[0] }).default));
    loaded.set(grammar, ready);
  }
  await ready;
  return h;
}
