import { cacheLength, stepWork, totalWork } from "./growth";

describe("work with and without a KV cache", () => {
  it("does the same prefill either way", () => {
    expect(stepWork(4, 0)).toEqual({ kvWith: 4, kvWithout: 4, dotsWith: 10, dotsWithout: 10 });
  });

  it("projects one token per decode step with a cache, the whole sequence without", () => {
    expect(cacheLength(4, 3)).toBe(7);
    expect(stepWork(4, 3)).toEqual({ kvWith: 1, kvWithout: 7, dotsWith: 7, dotsWithout: 28 });
  });

  it("adds up to P + s projections with a cache and a quadratic count without", () => {
    // P = 100 prompt tokens, prefill then 99 decode steps: 100 generated tokens (the kv-cache-mechanics quiz).
    const t = totalWork(100, 99);
    expect(t.kvWith).toBe(199);
    expect(t.kvWithout).toBe(14950); // 100 · 100 + (0 + 1 + … + 99)
    expect(t.dotsWith).toBe(19900); // 5050 for the prefill, then 101 + … + 199
    expect(t.dotsWithout).toBe(1166650); // Σ n(n + 1) / 2 for n = 100 … 199
  });
});
