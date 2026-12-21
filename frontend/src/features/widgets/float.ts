/**
 * Binary floating-point formats, emulated exactly in JavaScript doubles (pure functions, no DOM).
 * Shared by the float-explorer and softmax-playground widgets.
 *
 * A value of a format is held as its bit pattern (an unsigned integer below 2^32). Every format here has
 * fewer exponent and fraction bits than a double, so decoding is exact and encoding a double rounds once,
 * to nearest with ties to even, like IEEE 754 hardware.
 */

/**
 * How the all-ones exponent is used. "ieee": infinity (fraction 0) and NaN (any other fraction), as in FP32,
 * FP16, BF16 and FP8 E5M2. "nan-only": FP8 E4M3 (OCP "E4M3FN"), which gives up infinity to gain range: the
 * all-ones exponent holds normal numbers, and only the all-ones pattern is NaN.
 */
export type Specials = "ieee" | "nan-only";

export type FloatFormat = {
  id: FormatId;
  label: string;
  /** For tight controls such as the format switcher. */
  shortLabel: string;
  exponentBits: number;
  fractionBits: number;
  specials: Specials;
};

export type FormatId = "fp32" | "fp16" | "bf16" | "e5m2" | "e4m3";

export const FORMATS: Readonly<Record<FormatId, FloatFormat>> = {
  fp32: { id: "fp32", label: "FP32", shortLabel: "FP32", exponentBits: 8, fractionBits: 23, specials: "ieee" },
  fp16: { id: "fp16", label: "FP16", shortLabel: "FP16", exponentBits: 5, fractionBits: 10, specials: "ieee" },
  bf16: { id: "bf16", label: "BF16", shortLabel: "BF16", exponentBits: 8, fractionBits: 7, specials: "ieee" },
  e5m2: { id: "e5m2", label: "FP8 E5M2", shortLabel: "E5M2", exponentBits: 5, fractionBits: 2, specials: "ieee" },
  e4m3: { id: "e4m3", label: "FP8 E4M3", shortLabel: "E4M3", exponentBits: 4, fractionBits: 3, specials: "nan-only" },
};

export const FORMAT_IDS = ["fp32", "fp16", "bf16", "e5m2", "e4m3"] as const satisfies readonly FormatId[];

export function isFormatId(value: unknown): value is FormatId {
  return typeof value === "string" && Object.hasOwn(FORMATS, value);
}

export type FloatClass = "zero" | "subnormal" | "normal" | "infinity" | "nan";

export type Fields = { sign: number; exponent: number; fraction: number };

export const totalBits = (f: FloatFormat): number => 1 + f.exponentBits + f.fractionBits;
export const bias = (f: FloatFormat): number => 2 ** (f.exponentBits - 1) - 1;
const maxExponentField = (f: FloatFormat): number => 2 ** f.exponentBits - 1;
const maxFraction = (f: FloatFormat): number => 2 ** f.fractionBits - 1;
export const hasInfinity = (f: FloatFormat): boolean => f.specials === "ieee";
/**
 * The bit pattern, without sign, of the largest finite magnitude: just below the all-ones exponent in IEEE-style
 * formats, just below the single all-ones NaN pattern otherwise.
 */
const maxFinitePattern = (f: FloatFormat): number =>
  hasInfinity(f) ? maxExponentField(f) * 2 ** f.fractionBits - 1 : 2 ** (f.exponentBits + f.fractionBits) - 2;
/** The bit pattern without its sign bit. */
const magnitudeBits = (f: FloatFormat, bits: number): number => bits % 2 ** (f.exponentBits + f.fractionBits);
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
  const allOnesExponent = exponent === maxExponentField(f);
  if (hasInfinity(f)) {
    if (allOnesExponent) return fraction === 0 ? "infinity" : "nan";
  } else if (allOnesExponent && fraction === maxFraction(f)) {
    return "nan";
  }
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

/**
 * The bit pattern of the format value nearest to `value` (ties to even). Too large becomes infinity, or NaN in
 * a format without infinity (the OCP FP8 spec's non-saturating conversion; quantization code clamps first).
 */
export function encode(f: FloatFormat, value: number): number {
  const nan = (sign: number) =>
    hasInfinity(f)
      ? pack(f, { sign, exponent: maxExponentField(f), fraction: 2 ** (f.fractionBits - 1) })
      : pack(f, { sign, exponent: maxExponentField(f), fraction: maxFraction(f) });
  if (Number.isNaN(value)) return nan(0);
  const sign = value < 0 || Object.is(value, -0) ? 1 : 0;
  const a = Math.abs(value);
  const overflow = hasInfinity(f) ? pack(f, { sign, exponent: maxExponentField(f), fraction: 0 }) : nan(sign);
  if (a === Infinity) return overflow;
  if (a === 0) return pack(f, { sign, exponent: 0, fraction: 0 });

  // Count in steps of the spacing at this magnitude (never finer than the subnormal step). For a normal
  // number `steps` includes the implicit leading 1 (it lies in [2^f, 2^(f+1)]), so adding it to the
  // exponent's offset packs exponent field and fraction at once. Rounding up to 2^(f+1) carries into the
  // next exponent by itself, and a subnormal rounding up to 2^f becomes the smallest normal.
  const exponent = Math.max(binaryExponent(a), minExponent(f));
  const steps = roundHalfEven(a / 2 ** (exponent - f.fractionBits));
  const magnitude = (exponent - minExponent(f)) * 2 ** f.fractionBits + steps;
  // Rounded past the largest finite value: overflow, as round-to-nearest does.
  if (magnitude > maxFinitePattern(f)) return overflow;
  return sign * 2 ** (f.exponentBits + f.fractionBits) + magnitude;
}

/** `value` rounded to the nearest number the format can hold. */
export function round(f: FloatFormat, value: number): number {
  return decode(f, encode(f, value));
}

/** Largest finite value, smallest positive normal and subnormal, and the gap after 1 (machine epsilon). */
export function limits(f: FloatFormat): { max: number; minNormal: number; minSubnormal: number; epsilon: number } {
  return {
    max: decode(f, maxFinitePattern(f)),
    minNormal: 2 ** minExponent(f),
    minSubnormal: 2 ** (minExponent(f) - f.fractionBits),
    epsilon: 2 ** -f.fractionBits,
  };
}

/**
 * Distance from a finite value to the next larger magnitude in this format (one unit in the last place); null
 * when there is none: NaN, infinity, and the largest finite value, whose successor is infinity or NaN.
 */
export function ulp(f: FloatFormat, bits: number): number | null {
  const kind = classify(f, bits);
  if (kind === "nan" || kind === "infinity" || magnitudeBits(f, bits) === maxFinitePattern(f)) return null;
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
