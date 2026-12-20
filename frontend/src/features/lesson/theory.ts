/**
 * Split theory.md into Markdown and directive blocks (docs/03, "theory.md").
 * Mirrors backend/app/content/directives.py: same directive regex, and nothing inside a fenced code block counts.
 */

import { slug } from "github-slugger";
import { plainText } from "@/shared/markdown";

export type CalloutTone = "note" | "warning" | "tip";

export type TheoryBlock =
  | { kind: "markdown"; source: string }
  | { kind: "question"; id: string }
  | { kind: "exercise"; id: string }
  | { kind: "widget"; name: string; props: Record<string, unknown> }
  | { kind: "callout"; tone: CalloutTone; source: string }
  | { kind: "invalid"; line: number; message: string };

const DIRECTIVE = /^:::(question|exercise|widget)[ \t]+(\S+)(?:[ \t]+(.*?))?[ \t]*$/;
const CALLOUT_OPEN = /^:::(note|warning|tip)[ \t]*$/;
const CALLOUT_CLOSE = /^:::[ \t]*$/;
/** Same pattern as `_FENCE` in backend/app/content/directives.py: an unclosed fence is not a fence. */
const FENCE = /^(```|~~~)[\s\S]*?^\1[ \t]*$/gm;

/** Drop blank lines at both ends, keeping the first line's indentation (indented code depends on it). */
function trimBlankLines(lines: readonly string[]): string {
  let start = 0;
  let end = lines.length;
  while (start < end && !lines[start]?.trim()) start += 1;
  while (end > start && !lines[end - 1]?.trim()) end -= 1;
  return lines.slice(start, end).join("\n");
}

function parseProps(raw: string): Record<string, unknown> | string {
  try {
    const value: unknown = JSON.parse(raw);
    if (typeof value === "object" && value !== null && !Array.isArray(value)) return value as Record<string, unknown>;
    return "widget props must be a JSON object";
  } catch {
    return "widget props are not valid JSON";
  }
}

function directive(match: RegExpExecArray, line: number): TheoryBlock {
  const [, kind, target = "", raw] = match;
  if (kind === "widget") {
    if (!raw) return { kind: "widget", name: target, props: {} };
    const props = parseProps(raw);
    return typeof props === "string" ? { kind: "invalid", line, message: props } : { kind: "widget", name: target, props };
  }
  if (raw) return { kind: "invalid", line, message: `unexpected text after :::${kind ?? ""} ${target}` };
  return kind === "question" ? { kind: "question", id: target } : { kind: "exercise", id: target };
}

/** For each line, whether it belongs to a fenced code block (opening and closing lines included). */
function fencedLines(lines: readonly string[]): boolean[] {
  const fenced = lines.map(() => false);
  const text = lines.join("\n");
  for (const match of text.matchAll(FENCE)) {
    const first = text.slice(0, match.index).split("\n").length - 1;
    const count = match[0].split("\n").length;
    for (let i = first; i < first + count; i += 1) fenced[i] = true;
  }
  return fenced;
}

/** A first-line `# Title` repeats the page title, which the page already shows as its h1. */
function withoutTitle(lines: readonly string[]): string[] {
  const first = lines.findIndex((line) => line.trim() !== "");
  return first >= 0 && /^#[ \t]+\S/.test(lines[first] ?? "") ? lines.slice(first + 1) : [...lines];
}

export function splitTheory(markdown: string): TheoryBlock[] {
  const lines = withoutTitle(markdown.split(/\r?\n/));
  const blocks: TheoryBlock[] = [];
  const fenced = fencedLines(lines);
  let text: string[] = [];
  let callout: { tone: CalloutTone; lines: string[] } | null = null;

  const flushText = () => {
    const source = trimBlankLines(text);
    if (source) blocks.push({ kind: "markdown", source });
    text = [];
  };

  for (const [index, line] of lines.entries()) {
    const inFence = fenced[index] ?? false;
    if (callout) {
      if (!inFence && CALLOUT_CLOSE.test(line)) {
        blocks.push({ kind: "callout", tone: callout.tone, source: trimBlankLines(callout.lines) });
        callout = null;
      } else {
        callout.lines.push(line);
      }
      continue;
    }
    const match = inFence ? null : DIRECTIVE.exec(line);
    const open = inFence ? null : CALLOUT_OPEN.exec(line);
    if (match) {
      flushText();
      blocks.push(directive(match, index + 1));
    } else if (open) {
      flushText();
      callout = { tone: open[1] as CalloutTone, lines: [] };
    } else {
      text.push(line);
    }
  }

  if (callout) blocks.push({ kind: "callout", tone: callout.tone, source: trimBlankLines(callout.lines) });
  flushText();
  return blocks;
}

/** Ids embedded by directives, so the page can list the rest at the end (docs/03: nothing is ever lost). */
export function embeddedIds(blocks: readonly TheoryBlock[], kind: "question" | "exercise"): Set<string> {
  return new Set(blocks.flatMap((b) => (b.kind === kind ? [b.id] : [])));
}

export type Heading = { id: string; text: string };

/** The h2 headings for the contents list. Ids match rehype-slug, which uses the same github-slugger. */
export function headings(blocks: readonly TheoryBlock[]): Heading[] {
  return headingTexts(blocks).map((text) => ({ id: slug(plainText(text)), text: plainText(text) }));
}

function headingTexts(blocks: readonly TheoryBlock[]): string[] {
  return blocks.flatMap((b) => {
    if (b.kind !== "markdown") return [];
    const lines = b.source.split("\n");
    const fenced = fencedLines(lines);
    return lines.flatMap((line, i) => {
      if (fenced[i]) return [];
      const h = /^##[ \t]+(.+?)[ \t#]*$/.exec(line);
      return h?.[1] ? [h[1]] : [];
    });
  });
}
