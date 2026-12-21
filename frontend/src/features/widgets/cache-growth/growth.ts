/**
 * Work done per layer by autoregressive generation, with and without a KV cache (lesson kv-cache-mechanics).
 *
 * Step 0 is the prefill: the P prompt tokens go through the model together and the first new token comes out.
 * Step s ≥ 1 feeds the token produced by step s - 1, at position P + s, and produces the next one.
 * Without a cache every step re-runs the whole sequence so far; with one, only the new token is projected,
 * and its single query attends to every cached key.
 */

export type Work = { kvWith: number; kvWithout: number; dotsWith: number; dotsWithout: number };

/** Causal attention over n tokens: query i looks at keys 1..i, so n(n+1)/2 dot products. */
function causalDots(n: number): number {
  return (n * (n + 1)) / 2;
}

/** Tokens in the cache once step `step` is done (the token it just produced is not in it yet). */
export function cacheLength(prompt: number, step: number): number {
  return prompt + step;
}

/** Work of one step, per layer: K/V vectors projected and q·k dot products. */
export function stepWork(prompt: number, step: number): Work {
  if (step === 0) {
    const dots = causalDots(prompt);
    return { kvWith: prompt, kvWithout: prompt, dotsWith: dots, dotsWithout: dots };
  }
  const n = cacheLength(prompt, step);
  return { kvWith: 1, kvWithout: n, dotsWith: n, dotsWithout: causalDots(n) };
}

/** Work of steps 0..step together, per layer. */
export function totalWork(prompt: number, step: number): Work {
  const total: Work = { kvWith: 0, kvWithout: 0, dotsWith: 0, dotsWithout: 0 };
  for (let s = 0; s <= step; s++) {
    const w = stepWork(prompt, s);
    total.kvWith += w.kvWith;
    total.kvWithout += w.kvWithout;
    total.dotsWith += w.dotsWith;
    total.dotsWithout += w.dotsWithout;
  }
  return total;
}
