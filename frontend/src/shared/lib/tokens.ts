/** Reading design tokens (shared/ui/tokens.css) from script, for libraries that take colours as values. */

/** "#abc" -> "#aabbcc": minifiers shorten the tokens, and some libraries (Monaco) take six digits only. */
export function toLongHex(value: string): string | null {
  const hex = /^#([0-9a-f]{3}|[0-9a-f]{6})$/i.exec(value.trim())?.[1];
  if (!hex) return null;
  const long = hex.length === 3 ? hex.replace(/./g, "$&$&") : hex;
  return `#${long.toLowerCase()}`;
}

/** A colour token as `#rrggbb`; a token that is not plain hex is a theme bug, reported loudly. */
export function readColorToken(style: CSSStyleDeclaration, variable: string): string {
  const raw = style.getPropertyValue(variable);
  const hex = toLongHex(raw);
  if (!hex) throw new Error(`design token ${variable} is not a hex colour: "${raw.trim()}"`);
  return hex;
}

/** Any other token (a font stack, a size), trimmed. */
export function readToken(style: CSSStyleDeclaration, variable: string): string {
  return style.getPropertyValue(variable).trim();
}
