/**
 * Scaled dot-product attention on tiny matrices for the attention-matrix widget: seeded random Q and K,
 * the score matrix with or without the 1/sqrt(d_k) scale and the causal mask, and the row-wise softmax.
 */

export type Matrix = readonly (readonly number[])[];

/** A small, fast, seeded PRNG (mulberry32): the same seed draws the same matrices on every render. */
function uniform(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** A rows × cols matrix of independent N(0, 1) samples (Box-Muller). */
export function gaussianMatrix(rows: number, cols: number, seed: number): Matrix {
  const next = uniform(seed);
  const normal = (): number => {
    const u = 1 - next(); // in (0, 1], so log(u) is finite
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * next());
  };
  return Array.from({ length: rows }, () => Array.from({ length: cols }, normal));
}

function dot(a: readonly number[], b: readonly number[]): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += (a[i] ?? 0) * (b[i] ?? 0);
  return s;
}

export type ScoreOptions = { scaled: boolean; causal: boolean };

/** S[i][j] = q_i · k_j, divided by sqrt(d_k) when scaled; -inf where the causal mask hides a future key (j > i). */
export function scores(q: Matrix, k: Matrix, { scaled, causal }: ScoreOptions): Matrix {
  const dk = q[0]?.length ?? 1;
  const scale = scaled ? 1 / Math.sqrt(dk) : 1;
  return q.map((qi, i) => k.map((kj, j) => (causal && j > i ? -Infinity : dot(qi, kj) * scale)));
}

/** Softmax of every row, subtracting the row max first; -inf entries get weight exactly 0. */
export function softmaxRows(s: Matrix): Matrix {
  return s.map((row) => {
    const m = Math.max(...row);
    const e = row.map((x) => (x === -Infinity ? 0 : Math.exp(x - m)));
    const total = e.reduce((a, b) => a + b, 0);
    return e.map((x) => x / total);
  });
}

/** Standard deviation of the finite scores: about sqrt(d_k) unscaled, about 1 scaled. */
export function scoreSpread(s: Matrix): number {
  const xs = s.flat().filter(Number.isFinite);
  if (xs.length === 0) return 0;
  const mean = xs.reduce((a, b) => a + b, 0) / xs.length;
  return Math.sqrt(xs.reduce((a, x) => a + (x - mean) ** 2, 0) / xs.length);
}

/** The mean over rows of the largest weight: near 1 means softmax has collapsed onto one key per query. */
/**
 * Mean over rows of each row's largest weight, counting only rows whose query may look at two or more keys:
 * under a causal mask the first row has a single key and a weight of 1 whatever the scores, which says nothing
 * about how peaked softmax is. NaN if no row qualifies.
 */
export function meanPeak(weights: Matrix, scores: Matrix): number {
  const peaks = weights.filter((_, i) => (scores[i] ?? []).filter(Number.isFinite).length >= 2).map((row) => Math.max(...row));
  return peaks.length === 0 ? Number.NaN : peaks.reduce((a, b) => a + b, 0) / peaks.length;
}

/** Highest ink (percent of the dark heat end) behind dark text, and lowest behind light text: both keep 4.5:1. */
export const INK_LIGHT_MAX = 42;
export const INK_DARK_MIN = 60;

/**
 * Background ink for a weight in [0, 1]. Weights up to 0.5 map to 0-42 % (dark text), above to 60-100 %
 * (light text): the jump at 0.5 skips the middle band where neither text colour is readable.
 */
export function inkFor(weight: number): number {
  const w = Math.min(1, Math.max(0, weight));
  return w <= 0.5 ? (w / 0.5) * INK_LIGHT_MAX : INK_DARK_MIN + ((w - 0.5) / 0.5) * (100 - INK_DARK_MIN);
}
