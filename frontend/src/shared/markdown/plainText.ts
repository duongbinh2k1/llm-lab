/** Markdown as a screen reader should hear it: no code ticks, emphasis marks or math dollars. */
export function plainText(markdown: string): string {
  return markdown
    .replace(/[`*_]/g, "")
    .replace(/\$([^$]+)\$/g, "$1")
    .trim();
}
