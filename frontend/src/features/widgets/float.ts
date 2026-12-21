/**
 * Binary floating-point formats, emulated exactly in JavaScript doubles (pure functions, no DOM).
 * Shared by the float-explorer and softmax-playground widgets.
 *
 * A value of a format is held as its bit pattern (an unsigned integer below 2^32). Every format here has
 * fewer exponent and fraction bits than a double, so decoding is exact and encoding a double rounds once,
 * to nearest with ties to even, like IEEE 754 hardware.
 */

export type FloatFormat = {
  id: FormatId;
  label: string;
  exponentBits: number;
  fractionBits: number;
};

export type FormatId = "fp32" | "fp16" | "bf16";

export const FORMATS: Readonly<Record<FormatId, FloatFormat>> = {
  fp32: { id: "fp32", label: "FP32", exponentBits: 8, fractionBits: 23 },
  fp16: { id: "fp16", label: "FP16", exponentBits: 5, fractionBits: 10 },
  bf16: { id: "bf16", label: "BF16", exponentBits: 8, fractionBits: 7 },
};

export const FORMAT_IDS: readonly FormatId[] = ["fp32", "fp16", "bf16"];

export function isFormatId(value: unknown): value is FormatId {
  return typeof value === "string" && Object.hasOwn(FORMATS, value);
}

export type FloatClass = "zero" | "subnormal" | "normal" | "infinity" | "nan";

export type Fields = { sign: number; exponent: number; fraction: number };

export const totalBits = (f: FloatFormat): number => 1 + f.exponentBits + f.fractionBits;
export const bias = (f: FloatFormat): number => 2 ** (f.exponentBits - 1) - 1;
const maxExponentField = (f: FloatFormat): number => 2 ** f.exponentBits - 1;
/** The exponent of the smallest normal number (also the scale of subnormals). */
const minExponent = (f: FloatFormat): number => 1 - bias(f);

export function fields(f: FloatFormat, bits: number): Fields {
  return {
    sign: Math.floor(bits / 2 ** (f.exponentBits + f.fractionBits)) % 2,
    exponent: Math.floor(bits / 2 ** f.fractionBits) % 2 ** f.exponentBits,
    fraction: bits % 2 ** f.fractionBits,
  };
}

function pack(f: FloatFormat, { sign, exponent, fraction }: Fields): number {
  return (sign * 2 ** f.exponentBits + exponent) * 2 ** f.fractionBits + fraction;
}

export function classify(f: FloatFormat, bits: number): FloatClass {
  const { exponent, fraction } = fields(f, bits);
  if (exponent === maxExponentField(f)) return fraction === 0 ? "infinity" : "nan";
  if (exponent === 0) return fraction === 0 ? "zero" : "subnormal";
  return "normal";
}

/** The exact value of a bit pattern. */
export function decode(f: FloatFormat, bits: number): number {
  const { sign, exponent, fraction } = fields(f, bits);
  const signed = (v: number) => (sign ? -v : v);
  switch (classify(f, bits)) {
    case "nan":
      return Number.NaN;
    case "infinity":
      return signed(Infinity);
    case "zero":
      return signed(0);
    case "subnormal":
      return signed(fraction * 2 ** (minExponent(f) - f.fractionBits));
    case "normal":
      return signed((2 ** f.fractionBits + fraction) * 2 ** (exponent - bias(f) - f.fractionBits));
  }
}

/** Round half to even: what the hardware does with a value exactly between two neighbours. */
function roundHalfEven(x: number): number {
  const floor = Math.floor(x);
  const rest = x - floor;
  if (rest > 0.5) return floor + 1;
  if (rest < 0.5) return floor;
  return floor % 2 === 0 ? floor : floor + 1;
}

/** The exponent e with 2^e <= a < 2^(e+1), for a finite a > 0 (exact, unlike Math.log2). */
function binaryExponent(a: number): number {
  let e = Math.floor(Math.log2(a));
  if (2 ** e > a) e -= 1;
  else if (2 ** (e + 1) <= a) e += 1;
  return e;
}

/** The bit pattern of the format value nearest to `value` (ties to even); too large becomes infinity. */
export function encode(f: FloatFormat, value: number): number {
  if (Number.isNaN(value)) return pack(f, { sign: 0, exponent: maxExponentField(f), fraction: 2 ** (f.fractionBits - 1) });
  const sign = value < 0 || Object.is(value, -0) ? 1 : 0;
  const a = Math.abs(value);
  const infinity = pack(f, { sign, exponent: maxExponentField(f), fraction: 0 });
  if (a === Infinity) return infinity;
  if (a === 0) return pack(f, { sign, exponent: 0, fraction: 0 });

  // Count in steps of the spacing at this magnitude (never finer than the subnormal step). For a normal
  // number `steps` includes the implicit leading 1 (it lies in [2^f, 2^(f+1)]), so adding it to the
  // exponent's offset packs exponent field and fraction at once. Rounding up to 2^(f+1) carries into the
  // next exponent by itself, and a subnormal rounding up to 2^f becomes the smallest normal.
  const exponent = Math.max(binaryExponent(a), minExponent(f));
  const steps = roundHalfEven(a / 2 ** (exponent - f.fractionBits));
  const magnitude = (exponent - minExponent(f)) * 2 ** f.fractionBits + steps;
  // Above the largest finite value: overflow to infinity, as round-to-nearest does.
  if (magnitude >= maxExponentField(f) * 2 ** f.fractionBits) return infinity;
  return sign * 2 ** (f.exponentBits + f.fractionBits) + magnitude;
}

/** `value` rounded to the nearest number the format can hold. */
export function round(f: FloatFormat, value: number): number {
  return decode(f, encode(f, value));
}

/** Largest finite value, smallest positive normal and subnormal, and the gap after 1 (machine epsilon). */
export function limits(f: FloatFormat): { max: number; minNormal: number; minSubnormal: number; epsilon: number } {
  return {
    max: (2 - 2 ** -f.fractionBits) * 2 ** bias(f),
    minNormal: 2 ** minExponent(f),
    minSubnormal: 2 ** (minExponent(f) - f.fractionBits),
    epsilon: 2 ** -f.fractionBits,
  };
}

/** Distance from a finite value to the next larger magnitude in this format (one unit in the last place). */
export function ulp(f: FloatFormat, bits: number): number | null {
  const kind = classify(f, bits);
  if (kind === "nan" || kind === "infinity") return null;
  const { exponent } = fields(f, bits);
  return 2 ** (Math.max(exponent, 1) - bias(f) - f.fractionBits);
}

/** Flip bit `index` (0 = least significant). */
export function toggleBit(bits: number, index: number): number {
  const weight = 2 ** index;
  return Math.floor(bits / weight) % 2 === 1 ? bits - weight : bits + weight;
}

export function bitAt(bits: number, index: number): 0 | 1 {
  return Math.floor(bits / 2 ** index) % 2 === 1 ? 1 : 0;
}

/**
 * The exact decimal expansion of a finite double: every binary fraction has one. "0.1" in FP16 is
 * really 0.0999755859375; showing that is the point of the widget.
 */
export function exactDecimal(value: number): string {
  if (!Number.isFinite(value)) return String(value);
  if (value === 0) return Object.is(value, -0) ? "-0" : "0";
  const sign = value < 0 ? "-" : "";
  let mantissa = Math.abs(value);
  let shift = 0; // value = mantissa / 2^shift, with mantissa an integer
  while (!Number.isInteger(mantissa)) {
    mantissa *= 2;
    shift += 1;
  }
  if (shift === 0) return sign + BigInt(mantissa).toString();
  // m / 2^k = m * 5^k / 10^k
  const digits = (BigInt(mantissa) * 5n ** BigInt(shift)).toString().padStart(shift + 1, "0");
  const whole = digits.slice(0, -shift);
  const fraction = digits.slice(-shift).replace(/0+$/, "");
  return `${sign}${whole}${fraction ? `.${fraction}` : ""}`;
}

/**
 * A learner-typed number: comma or point as the decimal mark, "inf", "-inf" and "nan" allowed.
 * The text becomes a double first, then `encode` rounds it into the format. A decimal with more than ~17
 * significant digits lying within a hair of a tie can therefore round differently from a correctly rounded
 * decimal-to-FP16 conversion; no learner types such numbers, so the widget accepts that.
 */
export function parseNumber(text: string): number | null {
  const t = text.trim().toLowerCase().replace(/\s+/g, "");
  if (/^[+-]?(inf|infinity|∞)$/.test(t)) return t.startsWith("-") ? -Infinity : Infinity;
  if (t === "nan") return Number.NaN;
  const normalized = t.replace(",", ".");
  if (!/^[+-]?(\d+\.?\d*|\.\d+)(e[+-]?\d+)?$/.test(normalized)) return null;
  return Number(normalized);
}
