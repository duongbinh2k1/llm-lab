/**
 * Softmax computed the way a kernel in a narrow float format computes it: every intermediate result is
 * rounded to the format, so overflow, underflow and 0/0 happen exactly where they would on hardware.
 */
import { round, type FloatFormat } from "../float";

export type SoftmaxRun = {
  /** What was fed to exp: x itself (naive) or x - max (stable). */
  exponents: number[];
  exps: number[];
  sum: number;
  probabilities: number[];
};

export type Failure = "overflow" | "sum-overflow" | "underflow" | null;

function run(format: FloatFormat, exponents: readonly number[]): SoftmaxRun {
  const r = (v: number) => round(format, v);
  const exps = exponents.map((z) => r(Math.exp(z)));
  // Summed left to right, rounding after each addition, as a sequential loop would.
  const sum = exps.reduce((acc, e) => r(acc + e), 0);
  return { exponents: [...exponents], exps, sum, probabilities: exps.map((e) => r(e / sum)) };
}

/** softmax(x) taken literally: exp of the logits themselves. */
export function naiveSoftmax(format: FloatFormat, logits: readonly number[]): SoftmaxRun {
  return run(format, logits.map((x) => round(format, x)));
}

/** softmax(x - max(x)): the largest exponent is 0, so nothing can overflow and the sum is at least 1. */
export function stableSoftmax(format: FloatFormat, logits: readonly number[]): SoftmaxRun {
  const xs = logits.map((x) => round(format, x));
  const m = Math.max(...xs);
  return run(format, xs.map((x) => round(format, x - m)));
}

/**
 * Why a run went wrong, if it did: an exp overflowed (inf / inf = NaN), every exp was finite but their sum
 * overflowed (e / inf = 0 everywhere), or every exp underflowed (0 / 0 = NaN).
 */
export function failure(result: SoftmaxRun): Failure {
  if (result.exps.some((e) => e === Infinity)) return "overflow";
  if (result.sum === Infinity) return "sum-overflow";
  if (result.sum === 0) return "underflow";
  return null;
}

/** True when shifting every logit by `shift` is exact in the format, so softmax must not change at all. */
export function shiftIsExact(format: FloatFormat, logits: readonly number[], shift: number): boolean {
  return logits.every((x) => round(format, round(format, x) + shift) === round(format, x) + shift);
}
