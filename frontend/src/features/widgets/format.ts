/** Numbers as the lessons write them: a comma for the decimal mark, "inf"/"NaN" spelled like NumPy prints them. */

const SHORT = new Intl.NumberFormat("vi-VN", { maximumSignificantDigits: 6, useGrouping: false });

export function formatShort(x: number): string {
  if (Number.isNaN(x)) return "NaN";
  if (!Number.isFinite(x)) return x > 0 ? "inf" : "-inf";
  if (Object.is(x, -0)) return "-0";
  const a = Math.abs(x);
  if (a === 0 || (a >= 1e-4 && a < 1e6)) return SHORT.format(x);
  return x.toExponential(5).replace(/\.?0+e/, "e").replace(".", ",");
}

/** A decimal string written with a point ("0.0999") in the lessons' comma style. */
export function withComma(decimal: string): string {
  return decimal.replace(".", ",");
}
