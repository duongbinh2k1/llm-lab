/** Shape checks for a question's public data: content comes over the wire, so nothing is trusted blindly. */

export type Item = { id: string; text: string };

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function isStringList(value: unknown): value is string[] {
  return Array.isArray(value) && value.every((v) => typeof v === "string");
}

function isItemList(value: unknown): value is Item[] {
  return Array.isArray(value) && value.every((v) => isRecord(v) && typeof v.id === "string" && typeof v.text === "string");
}

export function parseOptions(data: unknown): { options: string[] } | null {
  return isRecord(data) && isStringList(data.options) && data.options.length > 0 ? { options: data.options } : null;
}

export function parseNumeric(data: unknown): { unit: string | null } | null {
  if (!isRecord(data)) return null;
  const unit = data.unit ?? null;
  return unit === null || typeof unit === "string" ? { unit } : null;
}

export function parseCode(data: unknown): { code: string } | null {
  return isRecord(data) && typeof data.code === "string" ? { code: data.code } : null;
}

export function parseItems(data: unknown): { items: Item[] } | null {
  return isRecord(data) && isItemList(data.items) && data.items.length > 1 ? { items: data.items } : null;
}

export function parsePairs(data: unknown): { left: Item[]; right: Item[] } | null {
  return isRecord(data) && isItemList(data.left) && isItemList(data.right) && data.left.length > 0
    ? { left: data.left, right: data.right }
    : null;
}

/** Reveal values (docs/04): checked at use, so a malformed one shows nothing rather than something wrong. */
export function asIndex(value: unknown): number | null {
  return Number.isInteger(value) ? (value as number) : null;
}

export function asIndexList(value: unknown): number[] {
  return Array.isArray(value) ? value.filter((v): v is number => Number.isInteger(v)) : [];
}

export function asStringList(value: unknown): string[] {
  return isStringList(value) ? value : [];
}

export function asStringMap(value: unknown): Record<string, string> {
  if (!isRecord(value)) return {};
  return Object.fromEntries(Object.entries(value).filter((e): e is [string, string] => typeof e[1] === "string"));
}

export function asNumericReveal(value: unknown): { value: number; unit: string | null } | null {
  if (!isRecord(value) || typeof value.value !== "number") return null;
  return { value: value.value, unit: typeof value.unit === "string" ? value.unit : null };
}
