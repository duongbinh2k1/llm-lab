/**
 * docs/03: `$$...$$` is display math. remark-math only treats it so when the dollars stand on their own lines,
 * and renders a one-line `$$...$$` inline. Rewrite such lines into the block form, leaving fenced code untouched.
 */
const ONE_LINE_DISPLAY = /^([ \t]*)\$\$(.+?)\$\$[ \t]*$/;
const FENCE = /^[ \t]*(```|~~~)/;

export function normalizeDisplayMath(markdown: string): string {
  let fence: string | null = null;
  return markdown
    .split("\n")
    .map((line) => {
      const marker = FENCE.exec(line)?.[1];
      if (fence !== null) {
        if (marker === fence) fence = null;
        return line;
      }
      if (marker) {
        fence = marker;
        return line;
      }
      const math = ONE_LINE_DISPLAY.exec(line);
      if (!math) return line;
      const [, indent = "", body = ""] = math;
      return `${indent}$$\n${indent}${body.trim()}\n${indent}$$`;
    })
    .join("\n");
}
